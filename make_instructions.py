import logging
from dotenv import load_dotenv
from llm import complete, compact_elements
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,  # INFO, DEBUG, WARNING, ERROR
    format='%(asctime)s - %(levelname)s - %(message)s',  # include timestamp
    datefmt='%Y-%m-%d %H:%M:%S',
    force=True
)

# Load environment variables from a .env file
load_dotenv()

def write_instructions(filename: str, instructions: str):
    """
    Writes the generated instructions to a JSON file.
    """
    try:
        with open(filename, "r") as file:
            data = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        # If file doesn't exist or is empty/invalid, create new structure
        logging.warning("File %s not found or invalid, creating new", filename)
        data = {"message": "", "instructions": []}

    data.setdefault("instructions", [])
    data["instructions"].append(instructions)
    with open(filename, "w") as file:
        json.dump(data, file, indent=4)
    logging.info("Wrote instructions to %s", filename)
    return

async def make_instructions(prompt: str, context: list, session_file: str, language: str = "en") -> str:
    language_names = {
        "en": "English",
        "te": "Telugu",
        "hi": "Hindi",
        "ta": "Tamil",
        "kn": "Kannada",
    }

    target_language = language_names.get(language, "English")

    str_context = compact_elements(context)
    logging.info("Starting instruction generation process.")

    full_prompt = f"""You are helping an elderly person navigate websites. They need SIMPLE, step-by-step instructions.

USER'S REQUEST:
{prompt}

CURRENT WEBPAGE ELEMENTS:
{str_context}
TARGET LANGUAGE:
{target_language}

IMPORTANT LANGUAGE RULE:
Write every instruction entirely in {target_language}.
Do NOT write the instructions in English unless the selected target language is English.
YOUR TASK:
Create clear, numbered instructions to help them complete their request on THIS EXACT webpage they're currently on.

CRITICAL RULES:
1. PLAIN TEXT ONLY. Never use asterisks, bold, italics, backticks, or any other
   markdown. Put quotation marks around a label, never asterisks.
   BAD:  Click the area that says **Compose**.
   GOOD: Click the button that says "Compose".
2. ONE ACTION PER STEP. Never put two actions in a single step. Clicking a box
   and typing into it are two separate steps.
   BAD:  Click inside the box that says "To" and type their email address.
   GOOD: Click inside the box that says "To".
         Type their email address.
3. ALWAYS create steps. Even if the page looks different than you expect, give
   the best guidance you can with what is listed.
4. Be direct. Skip "look for" and "find" - say what to click or type.
5. Use simple language. Describe things as "the box that says X" or "the button
   that says Y".
6. Number every step, like "1. ", "2. ", "3. " at the start of each line.
7. No preamble. Start directly with step 1, with no intro sentence.
8. No duplicate actions. Do not make them click the same thing twice.

EXAMPLE (good):
1. Click inside the box that says "Email" near the top of the page.
2. Type your email address.
3. Click inside the box below that says "Password".
4. Type your password.
5. Click the blue button that says "Log In".

NOW RESPOND WITH NUMBERED STEPS ONLY:"""

    # Roomy budget: the steps themselves are short, but the model reasons first
    # and that reasoning is billed against max_tokens.
    output = await complete(full_prompt, max_tokens=2000)

    logging.info("Instruction generation process completed.")

    # Keep a record of what was generated, for Agent 2 and for debugging.
    write_instructions(session_file, output)

    return output