import logging
import re
from dotenv import load_dotenv
from llm import complete, compact_elements
import json

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    force=True
)

# Load environment variables
load_dotenv()


def save_selected_element(filename: str, step_number: int, step_text: str, selected_element: dict):
    """
    Saves the selected element for a specific step to the JSON file.
    """
    try:
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError):
        logging.error("Failed to read %s for saving", filename)
        return
    
    # Initialize selected_elements array if it doesn't exist
    if "selected_elements" not in data:
        data["selected_elements"] = []
    
    # Add or update the element for this step
    from datetime import datetime
    element_data = {
        "step_number": step_number,
        "step_text": step_text,
        "selected_element": selected_element,
        "timestamp": datetime.now().isoformat()
    }
    
    # Check if this step already exists, update it
    existing_index = next((i for i, item in enumerate(data["selected_elements"]) 
                          if item.get("step_number") == step_number), None)
    
    if existing_index is not None:
        data["selected_elements"][existing_index] = element_data
    else:
        data["selected_elements"].append(element_data)
    
    # Save back to file
    with open(filename, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)
    
    logging.info("Saved selected element for step %d to %s", step_number, filename)


def read_instructions(filename: str) -> str:
    """
    Reads the generated instructions from a JSON file.
    Returns the most recent instruction set as a string.
    """
    try:
        with open(filename, "r", encoding="utf-8") as file:
            data = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logging.error("Failed to read %s: %s", filename, str(e))
        return ""
    
    if "instructions" in data and len(data["instructions"]) > 0:
        instructions = data["instructions"][-1]  # Get the most recent
        logging.info("Read instructions from %s", filename)
        return instructions
    else:
        logging.error("No instructions found in %s", filename)
        return ""


def parse_steps_from_instructions(instructions: str) -> list[str]:
    """
    Parses the instructions string into individual steps.
    Assumes steps are numbered like "1. Step one\n2. Step two"
    """
    if not instructions or not instructions.strip():
        logging.error("EMPTY instructions received!")
        return []
    
    lines = instructions.split('\n')
    steps = []
    current_step = ""
    
    for line in lines:
        line = line.strip()
        # Check if line starts with a number followed by a period (e.g., "1.", "2.")
        if line and line[0].isdigit() and '.' in line[:4]:
            if current_step:
                steps.append(current_step.strip())
            current_step = line
        elif current_step:
            current_step += " " + line
    
    if current_step:
        steps.append(current_step.strip())
    
    if len(steps) == 0:
        logging.error("NO STEPS PARSED! Raw instructions: %s", instructions[:500])
    else:
        logging.info("Parsed %d steps from instructions", len(steps))
    
    return steps


def shortlist_for_step(step: str, elements: list[dict], limit: int = 25) -> list[dict]:
    """
    Narrows the page down to the elements plausibly named by this step.

    Agent 2 re-reads the page for every step, and a whole page of elements
    blows the free tier's per-minute token budget several steps in. Ranking by
    word overlap with the step keeps the calls small, and tends to *help*
    accuracy: the model sees a handful of real candidates instead of hundreds
    of near-identical menu items.

    Ties and misses are handled by topping up in DOM order, so the target is
    still present even when the step's wording shares nothing with its label.
    """
    if not elements or len(elements) <= limit:
        return elements or []

    stop = {"the", "a", "an", "on", "in", "at", "to", "of", "and", "or", "is", "it",
            "that", "this", "your", "you", "click", "type", "says", "button", "box",
            "inside", "into", "then", "next", "page", "with", "for"}
    words = {w for w in re.findall(r"[a-z0-9]+", step.lower()) if w not in stop and len(w) > 1}

    # Quoted labels are the strongest signal a step gives us.
    quoted = {q.lower() for q in re.findall(r'"([^"]+)"', step)}

    scored = []
    for index, element in enumerate(elements):
        text = str(element.get("text", "")).lower()
        element_words = set(re.findall(r"[a-z0-9]+", text))
        score = len(words & element_words)
        for phrase in quoted:
            if phrase and phrase in text:
                score += 10  # an exact quoted label beats any word overlap
        if score:
            scored.append((score, -index, element))

    scored.sort(reverse=True)
    shortlist = [element for _, _, element in scored[:limit]]

    # Top up in DOM order so a step whose wording matched nothing still has
    # something to choose from.
    if len(shortlist) < limit:
        seen = {id(e) for e in shortlist}
        for element in elements:
            if len(shortlist) >= limit:
                break
            if id(element) not in seen:
                shortlist.append(element)

    logging.info("Shortlisted %d of %d elements for this step", len(shortlist), len(elements))
    return shortlist


def strip_code_fence(text: str) -> str:
    """
    Removes a surrounding markdown code fence, if the model added one.

    The prompt asks for bare JSON, but models routinely wrap it in ```json ...
    ```. Without this the parse fails, the step is treated as informational,
    and the user is silently skipped past an element they needed to click.
    """
    text = text.strip()
    if not text.startswith("```"):
        return text

    lines = text.splitlines()[1:]  # drop the opening ``` (with or without a tag)
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


async def select_element_for_step(step: str, annotated_html: list[dict]) -> dict:
    """
    Identifies which element on the page matches the action this step asks for.
    
    Args:
        step: A single instruction step (e.g., "1. Click the microphone icon to unmute")
        annotated_html: List of interactive elements with id, tag, and text
        
    Returns:
        The element object that matches the step, or None if no interaction needed
    """
    logging.info("Selecting element for step: %s", step[:50])
    
    # Convert annotated HTML to a clean JSON string
    elements_json = compact_elements(shortlist_for_step(step, annotated_html))
    
    prompt = f"""You are an expert at matching user instructions to webpage elements for elderly users.

INSTRUCTION STEP:
{step}

AVAILABLE ELEMENTS:
{elements_json}

YOUR TASK:
Identify which element (if any) the user should interact with for this step.

MATCHING RULES:
1. **Action Words**: 
   - "click/tap/press" → look for buttons, links
   - "type/enter/input" → look for input fields, textareas
   - "select/choose" → look for select dropdowns, buttons
   
2. **Fuzzy Matching** (these are equivalent):
   - "Log in" = "Login" = "Sign in" = "Sign In" = "log in"
   - "Email" = "email address" = "E-mail"
   - "Password" = "pass" = "pwd"
   - "Search" = "Find" = magnifying glass icon
   
3. **Prioritize by Type**:
   - For "click the X button" → prefer tag="button" over tag="a"
   - For "type in X" → prefer tag="input" or textarea
   - Look at element's "type" and "role" fields for hints
   
4. **Informational Steps** (return null for these):
   - "Wait for..."
   - "You will see..."
   - "Remember to..."
   - Steps with NO specific element to click/type

EXAMPLES:
Step: "Click the Log In button"
Elements: [{{"id": "id-1", "tag": "button", "text": "Sign in"}}, {{"id": "id-2", "tag": "a", "text": "Register"}}]
→ Answer: {{"id": "id-1", "tag": "button", "text": "Sign in"}}
(matched because "Log In" ≈ "Sign in" and it's a button)

Step: "Type your email address in the email box"
Elements: [{{"id": "id-3", "tag": "input", "text": "Email or phone number", "type": "text"}}, {{"id": "id-4", "tag": "button", "text": "Submit"}}]
→ Answer: {{"id": "id-3", "tag": "input", "text": "Email or phone number", "type": "text"}}
(matched because it's an input field for email)

Step: "Wait for the page to load"
→ Answer: null
(informational, no interaction needed)

OUTPUT FORMAT:
- Return ONLY the JSON object of the matching element
- OR return: null
- NO explanations, NO extra text"""

    # The answer is one small JSON object, but the model reasons first and that
    # reasoning counts against max_tokens - hence the headroom.
    raw = await complete(prompt, max_tokens=1200)

    # Parse the AI response
    response = strip_code_fence(raw.strip())

    if response.lower() == "null" or not response:
        logging.info("No element interaction needed for this step")
        return None

    try:
        element = json.loads(response)
    except json.JSONDecodeError:
        logging.error("Failed to parse AI response as JSON: %s", response[:500])
        return None

    if not isinstance(element, dict) or not element.get("id"):
        logging.error("AI response is not an element object: %s", response[:500])
        return None

    logging.info("Selected element: %s", element.get("id"))
    return element


async def process_instructions_step_by_step(
    instructions_file: str, 
    annotated_html: list[dict],
    step_index: int = 0
) -> dict:
    """
    Processes a single step from the instructions and returns the element to interact with.
    
    Args:
        instructions_file: Path to JSON file containing instructions
        annotated_html: List of interactive elements from the webpage
        step_index: Which step to process (0-indexed)
        
    Returns:
        Dictionary with step info and selected element
    """
    # Read instructions
    instructions = read_instructions(instructions_file)
    if not instructions:
        return {"error": "No instructions found"}
    
    # Parse into steps
    steps = parse_steps_from_instructions(instructions)
    
    if step_index >= len(steps):
        logging.info("All steps completed!")
        return {
            "completed": True,
            "total_steps": len(steps),
            "message": "All steps completed!"
        }
    
    # Get the current step
    current_step = steps[step_index]
    logging.info("Processing step %d of %d", step_index + 1, len(steps))
    
    # Select the element for this step
    selected_element = await select_element_for_step(current_step, annotated_html)
    
    # Save the selected element to file
    save_selected_element(instructions_file, step_index + 1, current_step, selected_element)
    
    return {
        "step_number": step_index + 1,
        "total_steps": len(steps),
        "step_text": current_step,
        "selected_element": selected_element,
        "completed": False
    }



# Example usage
if __name__ == "__main__":
    import asyncio
    
    import sys
    from sessions import session_path

    # Element ids match what annotator.js emits ("id-N").
    sample_html = [
        {"id": "id-1", "tag": "button", "text": "Mute"},
        {"id": "id-2", "tag": "button", "text": "Unmute"},
        {"id": "id-3", "tag": "a", "text": "Settings"},
        {"id": "id-4", "tag": "div", "text": "Volume Control"},
    ]

    async def main():
        if len(sys.argv) < 2:
            print("Usage: python select_elements.py <session_id>")
            print("Run a question through /parse first to create one.")
            return

        result = await process_instructions_step_by_step(
            session_path(sys.argv[1]),
            sample_html,
            step_index=0
        )
        print(json.dumps(result, indent=2))

    asyncio.run(main())
