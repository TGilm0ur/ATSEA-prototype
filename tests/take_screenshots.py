"""Optional: take the three screenshots in tests/screenshots/. Needs `pip install -r requirements-dev.txt`, Google Chrome,
and the app running (streamlit run app.py --server.port 8599)."""
import asyncio, sys
from playwright.async_api import async_playwright
import os
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'screenshots') + os.sep
URL = os.environ.get('APP_URL', 'http://localhost:8599/')
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(channel='chrome', headless=True)
        pg = await b.new_page(viewport={'width': 1100, 'height': 1700})
        await pg.goto(URL); await pg.wait_for_timeout(3500)
        await pg.screenshot(path=OUT+'01_start.png')
        await pg.get_by_label('Molecule formula').fill('NH3')
        await pg.get_by_role('button', name='Generate cross section').click(); await pg.wait_for_timeout(4500)
        await pg.screenshot(path=OUT+'02_cross_section_NH3_300K.png')
        # back to start, then search 2-5 um
        await pg.get_by_text('Back to start').first.click(); await pg.wait_for_timeout(2500)
        await pg.get_by_text('µm', exact=True).click(); await pg.wait_for_timeout(500)
        await pg.get_by_role('spinbutton', name='From').fill('2'); await pg.keyboard.press('Tab'); await pg.get_by_role('spinbutton', name='To').fill('5'); await pg.keyboard.press('Tab')
        await pg.wait_for_timeout(500)
        await pg.get_by_role('button', name='Search').click(); await pg.wait_for_timeout(9000)
        await pg.screenshot(path=OUT+'03_search_2-5um.png')
        await b.close()
asyncio.run(main())
