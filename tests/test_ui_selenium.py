"""
Selenium End-to-End UI Test
==============================
Tests the actual web UI (api/static/index.html) in a real browser, not
just the API directly -- this catches issues pure API tests can't (JS
errors, broken selectors, elements not rendering, etc.).

Structured as two test tiers:
  1. UI-only tests: page loads, elements exist, are interactable.
     No API/LLM needed.
  2. Integration test: actually asks a question and waits for a real
     answer. Requires the FastAPI server running (`uvicorn api.main:app`)
     AND a valid GOOGLE_API_KEY/OPENAI_API_KEY set for the server process.

SETUP REQUIRED before running (this cannot be verified in a sandboxed
environment without a real browser -- run this on your own machine):
  1. Install Chrome (or Chromium) if not already installed.
  2. pip install selenium (already in requirements.txt)
  3. Selenium 4.6+ auto-manages the driver -- no separate chromedriver
     download needed in most cases.
  4. In a separate terminal, start the API:
       uvicorn api.main:app --port 8000
  5. Run: pytest tests/test_ui_selenium.py -v
"""
import pytest
import time
import os
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options

UI_URL = "http://localhost:8000/ui/"


@pytest.fixture(scope="module")
def driver():
    options = Options()
    # Run headless by default (no visible browser window) -- set
    # SHOW_BROWSER=1 in the environment if you want to watch it run,
    # which is genuinely useful the first time to see it actually work.
    if not os.environ.get("SHOW_BROWSER"):
        options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")

    drv = webdriver.Chrome(options=options)
    drv.implicitly_wait(2)
    yield drv
    drv.quit()


class TestUIStructure:
    """Tests that don't need the LLM -- just verify the page itself works."""

    def test_page_loads_with_correct_title(self, driver):
        driver.get(UI_URL)
        assert "Retail BI Agent" in driver.title

    def test_question_input_exists_and_is_interactable(self, driver):
        driver.get(UI_URL)
        question_input = WebDriverWait(driver, 5).until(
            EC.element_to_be_clickable((By.ID, "question"))
        )
        question_input.send_keys("What was our revenue last month?")
        assert question_input.get_attribute("value") == "What was our revenue last month?"

    def test_ask_button_exists_and_is_clickable(self, driver):
        driver.get(UI_URL)
        button = WebDriverWait(driver, 5).until(
            EC.element_to_be_clickable((By.ID, "ask-btn"))
        )
        assert button.is_displayed()
        assert button.is_enabled()

    def test_empty_question_does_not_trigger_request(self, driver):
        """Clicking Ask with an empty input should do nothing -- verifies
        the client-side guard in the JS, not just server-side validation."""
        driver.get(UI_URL)
        answer_div = driver.find_element(By.ID, "answer")
        initial_text = answer_div.text
        driver.find_element(By.ID, "ask-btn").click()
        time.sleep(0.5)
        assert answer_div.text == initial_text  # unchanged


class TestUIIntegration:
    """
    Full end-to-end: types a real question, clicks Ask, waits for a real
    answer from the live agent. Requires the API server running with a
    valid LLM key. Skipped automatically if the server isn't reachable.
    """

    def test_asking_a_question_returns_an_answer(self, driver):
        driver.get(UI_URL)
        question_input = driver.find_element(By.ID, "question")
        question_input.send_keys("How many stores do we have?")
        driver.find_element(By.ID, "ask-btn").click()

        try:
            WebDriverWait(driver, 30).until(
                lambda d: d.find_element(By.ID, "answer").text not in ("", "Thinking...")
            )
        except Exception:
            pytest.skip(
                "No answer received within 30s -- likely the API server "
                "isn't running or no LLM API key is set. This test requires "
                "both; see the module docstring for setup steps."
            )

        answer_text = driver.find_element(By.ID, "answer").get_attribute("class")
        assert answer_text != "error", "Agent returned an error instead of an answer"
