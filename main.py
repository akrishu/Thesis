"""
import requests
from bs4 import BeautifulSoup
import playwright
from playwright import chromium 

WEBSITE_URL = "https://my.rotaract3292.org/software/my-club/project-reports"
def test_website():
    print("Connecting to Rotaract website...")

    try:
        response = requests.get(
            WEBSITE_URL,
            timeout = 30,
            headers = {"User-Agent": "AcademicResearchBot/1.0"}
        )

        print("Status Code:", response.status_code)
        response.raise_for_status()

        soup = BeautifulSoup(response.text,"html.parser")

        print("\nWebsite Title:")
        print(soup.title.get_text(strip=True) if soup.title else"No title found")
        print("\nFinding reports links...\n")
        for link in soup. find_all("a",href =True):

            text = link.get_text("", strip =True)
            url = link["href"]

            if any(word in(text +"" + url).lower()
                   for word in["project", "report",".pdf"]):
                
                print("Reports:", text)
                print("Links:", url)
                print("_"* 50)
    except requests.RequestException as error:
        print("Website connection error:", error)

if __name__ =="__main__":
    test_website()
"""



from playwright.sync_api import sync_playwright
from pathlib import Path
import pandas as pd
import time

WEBSITE_URL = "https://my.rotaract3292.org/software/project-reports"
PROFILE_DIR = "browser_profile"

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def extract_rows(page):

    rows = page.locator("table tbody tr")

    records = []

    for i in range(rows.count()):

        cells = rows.nth(i).locator("td").all_inner_texts()

        if cells:
            records.append([cell.strip() for cell in cells])

    return records


def main():

    all_records = []

    with sync_playwright() as p:

        context = p.chromium.launch_persistent_context(
            user_data_dir=PROFILE_DIR,
            headless=False
        )

        page = context.pages[0] if context.pages else context.new_page()

        page.goto(WEBSITE_URL)

        print("\n1. Log in to your Rotaract account.")
        print("2. Open Reports.")
        print("3. Select Service Avenue.")
        print("4. Make sure the report table is visible.")

        input("\nPress ENTER after completing these steps...")

        headers = page.locator(
            "table thead th"
        ).all_inner_texts()

        if not headers:
            print("No table headers found!")
            context.close()
            return

        print("\nTable columns:", headers)

        page_number = 1

        while True:

            print(f"\nExtracting page {page_number}...")

            # Scroll down to display pagination
            page.evaluate(
                "window.scrollTo(0, document.body.scrollHeight)"
            )

            time.sleep(2)

            current_records = extract_rows(page)

            if not current_records:
                print("No records found.")
                break

            # KEEP ALL RECORDS INCLUDING DUPLICATES
            all_records.extend(current_records)

            print("Rows extracted:", len(current_records))
            print("Total records collected:", len(all_records))

            # Save progress after every page
            df = pd.DataFrame(
                all_records,
                columns=headers
            )

            df.to_csv(
                OUTPUT_DIR / "rotaract_progress.csv",
                index=False
            )

            # Find Next button
            next_selectors = [
                "a[rel='next']",
                "button[aria-label='Next']",
                "a[aria-label='Next']",
                ".paginate_button.next",
                "li.next a",
                "button:has-text('Next')",
                "a:has-text('Next')"
            ]

            next_button = None

            for selector in next_selectors:

                buttons = page.locator(selector)

                for i in range(buttons.count()):

                    button = buttons.nth(i)

                    if not button.is_visible():
                        continue

                    disabled = button.get_attribute("disabled")
                    aria_disabled = button.get_attribute("aria-disabled")
                    class_name = button.get_attribute("class") or ""

                    if disabled is not None:
                        continue

                    if aria_disabled == "true":
                        continue

                    if "disabled" in class_name.lower():
                        continue

                    next_button = button
                    break

                if next_button:
                    break

            if next_button is None:

                print("\nNext button not found or last page reached.")
                break

            # Identify current page before clicking
            first_report = current_records[0][0]

            next_button.scroll_into_view_if_needed()
            next_button.click()

            # Wait for next page data
            changed = False

            for _ in range(30):

                time.sleep(1)

                new_records = extract_rows(page)

                if new_records and new_records[0][0] != first_report:
                    changed = True
                    break

            if not changed:

                print("Page did not change. Stopping extraction.")
                break

            page_number += 1

        # Final Excel file
        if all_records:

            final_df = pd.DataFrame(
                all_records,
                columns=headers
            )

            final_df.to_excel(
                OUTPUT_DIR / "rotaract_all_reports.xlsx",
                index=False
            )

            print("\n========== EXTRACTION FINISHED ==========")
            print("Total pages visited:", page_number)
            print("Total records:", len(all_records))
            print("Duplicates: Preserved")
            print("File: output/rotaract_all_reports.xlsx")

        context.close()


if __name__ == "__main__":
    main()
