import json
import re
import gc
from difflib import SequenceMatcher

import streamlit as st
import torch
import pymupdf
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import PeftModel


# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI-Powered Quiz Generator",
    page_icon="📝",
    layout="wide",
)

st.title("📝 AI-Powered Quiz Generator")
st.caption(
    "Upload a study PDF, choose pages and generate medium-difficulty "
    "MCQs with verified source evidence."
)

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER_PATH = "/content/adapter_unzipped"


# ---------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Loading the fine-tuned Qwen model...")
def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU is not available. In Colab, select Runtime > Change runtime type > T4 GPU."
        )

    tokenizer = AutoTokenizer.from_pretrained(
        ADAPTER_PATH,
        trust_remote_code=True,
    )

    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )

    model = PeftModel.from_pretrained(
        base_model,
        ADAPTER_PATH,
    )
    model.eval()

    return tokenizer, model


# ---------------------------------------------------------
# TEXT AND JSON HELPERS
# ---------------------------------------------------------
def normalize_text(text):
    """Normalize text for evidence comparison."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def _answer_anchor_words(text):
    """Return simple normalized content-word roots for answer/evidence checks."""
    stop_words = {
        "about", "after", "also", "among", "because", "before", "being",
        "between", "could", "does", "during", "each", "from", "have",
        "into", "most", "only", "other", "should", "that", "their",
        "there", "these", "they", "this", "those", "through", "under",
        "using", "what", "when", "where", "which", "while", "with",
        "would", "your", "such", "than", "then", "them", "the", "and", "exist",
        "for", "are", "was", "were", "who", "how", "why", "its", "not",
        "new", "type", "way", "best", "most", "following", "following",
    }
    irregular = {"built": "build", "bought": "buy", "made": "make", "went": "go"}
    words = []
    for word in normalize_text(text).split():
        if word in stop_words or len(word) < 4:
            continue
        if word in irregular:
            word = irregular[word]
        elif word.endswith("ies") and len(word) > 5:
            word = word[:-3] + "y"
        elif word.endswith("ing") and len(word) > 6:
            word = word[:-3]
        elif word.endswith("ed") and len(word) > 5:
            word = word[:-2]
        elif word.endswith("s") and not word.endswith("ss") and len(word) > 4:
            word = word[:-1]
        # Normalize common noun/verb forms such as "creation" / "created".
        if word.endswith("ion") and len(word) > 5:
            word = word[:-3]
        if word in stop_words or len(word) < 4:
            continue
        words.append(word)
    return set(words)


def evidence_has_answer_anchor(correct_option, evidence):
    """Reject evidence that contains no identifiable content from the answer."""
    answer_words = _answer_anchor_words(correct_option)
    evidence_words = _answer_anchor_words(evidence)
    return bool(answer_words.intersection(evidence_words))


def _has_negated_claim(claim, text):
    """Detect a claim that is explicitly negated in a nearby phrase."""
    normalized = normalize_text(text)
    claim = normalize_text(claim)
    if not claim:
        return False
    # Handle common equivalent wording, e.g. "without restrictions" = "unrestricted".
    aliases = {
        "unrestricted": ["unrestricted", "without restrictions", "no restrictions"],
        "restricted": ["restricted", "with restrictions"],
        "allowed": ["allowed", "permitted", "authorized"],
        "prohibited": ["prohibited", "forbidden", "not allowed"],
        "legal": ["legal", "lawful"],
        "illegal": ["illegal", "unlawful"],
        "required": ["required", "mandatory"],
        "optional": ["optional", "not required"],
    }
    variants = aliases.get(claim, [claim])
    for variant in variants:
        v = re.escape(normalize_text(variant))
        # Negation within the same short clause before the claim.
        if re.search(r"\b(?:not|never|cannot|can't|doesnt|does not|isnt|is not|no longer)\b(?:\s+\w+){0,4}\s+" + v + r"\b", normalized):
            return True
    return False


def contradiction_with_source(correct_option, explanation, evidence):
    """Catch explicit polarity conflicts between an option and its source/explanation."""
    option = normalize_text(correct_option)
    checks = [normalize_text(evidence), normalize_text(explanation)]
    opposite_claims = {
        "unrestricted": ("unrestricted", "restricted"),
        "restricted": ("restricted", "unrestricted"),
        "allowed": ("allowed", "prohibited"),
        "permitted": ("allowed", "prohibited"),
        "prohibited": ("prohibited", "allowed"),
        "forbidden": ("prohibited", "allowed"),
        "legal": ("legal", "illegal"),
        "illegal": ("illegal", "legal"),
        "required": ("required", "optional"),
        "mandatory": ("required", "optional"),
        "optional": ("optional", "required"),
    }
    for word, (claim, opposite) in opposite_claims.items():
        if re.search(r"\b" + re.escape(word) + r"\b", option):
            for source_text in checks:
                if _has_negated_claim(claim, source_text):
                    return True, f"Correct option claims '{claim}', but the source or explanation explicitly negates it."
                # A direct opposite concept in the source is a warning only when negated claim is absent.
                if re.search(r"\b" + re.escape(opposite) + r"\b", source_text) and _has_negated_claim(opposite, source_text):
                    return True, f"Source wording conflicts with the polarity of the correct option ('{word}')."
    # Phrase-level case: "without restrictions" is equivalent to unrestricted.
    if re.search(r"\bwithout restrictions\b|\bno restrictions\b", option):
        for source_text in checks:
            if _has_negated_claim("unrestricted", source_text):
                return True, "The correct option says 'without restrictions', but the source/explanation says the use is not unrestricted."
    return False, ""


def extract_json_object(response):
    """Extract the first complete JSON object, respecting braces inside strings."""
    cleaned = response.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    start = cleaned.find("{")
    if start == -1:
        raise ValueError("Model response did not contain a JSON object.")

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(cleaned)):
        char = cleaned[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(cleaned[start:index + 1])
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON from model: {exc}")
    raise ValueError("Model response contained an incomplete JSON object.")


def normalize_options(raw_options):
    """Accept either an A-D dictionary or a four-item list."""
    if isinstance(raw_options, dict):
        options = {}
        for key in ("A", "B", "C", "D"):
            value = raw_options.get(key)
            if isinstance(value, str) and value.strip():
                options[key] = value.strip()
        return options

    if isinstance(raw_options, list) and len(raw_options) == 4:
        return {
            key: str(value).strip()
            for key, value in zip(("A", "B", "C", "D"), raw_options)
        }

    return {}


def validate_mcq(mcq, page_text):
    """Validate fields, four options, answer key and source evidence."""
    if not isinstance(mcq, dict):
        return False, "Response is not a JSON object."

    question = mcq.get("question")
    explanation = mcq.get("explanation")
    evidence = mcq.get("source_evidence")
    options = normalize_options(mcq.get("options"))

    if not isinstance(question, str) or len(question.strip()) < 12:
        return False, "Question is missing or too short."

    if not isinstance(explanation, str) or len(explanation.strip()) < 8:
        return False, "Explanation is missing or too short."

    if len(options) != 4:
        return False, "Exactly four valid options (A-D) are required."

    normalized_options = [normalize_text(v) for v in options.values()]
    if len(set(normalized_options)) != 4:
        return False, "Options must be different from one another."

    # Reject options that are almost copies of each other.
    for i in range(len(normalized_options)):
        for j in range(i + 1, len(normalized_options)):
            similarity = SequenceMatcher(
                None, normalized_options[i], normalized_options[j]
            ).ratio()
            if similarity >= 0.82:
                return False, "Two or more options are too similar. Generate distinct alternatives."

    answer = mcq.get("correct_answer")
    if not isinstance(answer, str):
        return False, "Correct answer must be a string."

    answer = answer.strip().upper()
    if answer not in ("A", "B", "C", "D"):
        # Also accept the complete correct option text.
        matching_keys = [
            key for key, value in options.items()
            if normalize_text(value) == normalize_text(mcq.get("correct_answer", ""))
        ]
        if len(matching_keys) == 1:
            answer = matching_keys[0]
        else:
            return False, "Correct answer must match A, B, C or D."

    if not isinstance(evidence, str) or len(evidence.strip()) < 25:
        return False, "Source evidence is missing or too short."

    evidence = evidence.strip()
    conflict, conflict_reason = contradiction_with_source(
        options[answer], explanation, evidence
    )
    if conflict:
        return False, f"Logical contradiction detected: {conflict_reason}"

    evidence_words = evidence.split()
    if not 8 <= len(evidence_words) <= 35:
        return False, "Source evidence must be one short quotation of 8-35 words."

    normalized_page = normalize_text(page_text)
    normalized_evidence = normalize_text(evidence)

    if not normalized_evidence or normalized_evidence not in normalized_page:
        return False, "Source evidence could not be matched exactly with the selected PDF page."

    # Paraphrased correct options are allowed. The second-pass reviewer
    # checks whether the quotation supports the answer's meaning.

    # Evidence must be a single sentence, not a list or a multi-fact paragraph.
    if evidence.count("\n") or evidence.count("\r"):
        return False, "Evidence must be one continuous sentence."
    if len(re.findall(r"[.!?]", evidence)) > 2:
        return False, "Evidence contains more than one sentence."

    return True, {
        "question": question.strip(),
        "options": options,
        "correct_answer": answer,
        "explanation": explanation.strip(),
        "source_evidence": evidence.strip(),
    }


# ---------------------------------------------------------
# MCQ GENERATION
# ---------------------------------------------------------

def _run_semantic_audit(tokenizer, model, prompt, max_new_tokens=320):
    """Run a deterministic, JSON-only semantic audit with the loaded Qwen model."""
    messages = [{"role": "user", "content": prompt}]
    try:
        chat = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        chat = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = tokenizer(
        chat, return_tensors="pt", truncation=True, max_length=10000
    ).to(model.device)

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.02,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    tokens = output[0][inputs["input_ids"].shape[1]:]
    return extract_json_object(
        tokenizer.decode(tokens, skip_special_tokens=True)
    )


def verify_mcq_semantics(tokenizer, model, page_text, mcq):
    """
    Use two separate, deterministic adversarial audits. Both must confirm
    that the quoted PDF sentence proves the marked answer and excludes
    the distractors. A quote that merely repeats a scenario is not enough.
    """
    mcq_json = json.dumps(mcq, ensure_ascii=False)
    passage = page_text[:9000]

    first_prompt = f"""
Act as a strict university examiner checking an AI-generated MCQ.
Use ONLY the PDF passage. You must independently verify the answer key.

MCQ:
{mcq_json}

PDF PASSAGE:
{passage}

Apply these rules carefully:
1. Check that the question is answerable from this passage, not general knowledge.
2. Check the marked correct option itself. The passage must support its full meaning.
3. The source quotation must be an actual sentence from the passage that proves
   WHY the marked option is correct. A sentence that only mentions the broad
   topic is not sufficient. It should contain an identifiable content term or
   clear word-form from the correct option, not just the general subject.
4. For a scenario/application question, the evidence must state the relevant
   definition, rule, property, or principle. Do NOT accept the scenario text
   repeated as evidence.
5. For NOT/EXCEPT questions, inspect all four options and confirm that the
   marked option is the only one that satisfies NOT/EXCEPT.
6. Each distractor must be clearly wrong according to this same passage.
   If another option could also be correct, reject.
7. The explanation must explain the marked option, not a different concept.
   It must not contradict the correct option.
8. Check polarity and negation carefully: words such as NOT, NEVER, WITHOUT,
   RESTRICTED, UNRESTRICTED, ALLOWED, PROHIBITED, REQUIRED and OPTIONAL can
   reverse the meaning. If the passage says a thing is NOT unrestricted, an
   option claiming it is unrestricted is WRONG. Reject any such contradiction.
9. Do not use outside knowledge to fill gaps. If the passage is ambiguous,
   incomplete, or does not uniquely establish the answer, reject.
9. The correct option may paraphrase the passage, but its meaning must be
   directly entailed by the supporting sentence(s).

Return ONLY JSON:
{{
  "verdict": "ACCEPT or REJECT",
  "correct_answer": "A/B/C/D",
  "question_matches_passage": true,
  "answer_directly_supported": true,
  "other_options_are_wrong": true,
  "explanation_supported": true,
  "why_correct": "Explain exactly how the quoted passage proves the marked option.",
  "why_others_wrong": "Briefly explain why each of the three other options is ruled out.",
  "supporting_quote": "Exact continuous 8-35 word quotation from the passage",
  "reason": "Brief reason"
}}
For every boolean field, use false if uncertain. Never guess.
"""
    first = _run_semantic_audit(tokenizer, model, first_prompt)

    required_true = (
        "question_matches_passage",
        "answer_directly_supported",
        "other_options_are_wrong",
        "explanation_supported",
    )
    first_ok = (
        str(first.get("verdict", "")).strip().upper() == "ACCEPT"
        and all(first.get(key) is True for key in required_true)
        and str(first.get("correct_answer", "")).strip().upper()
            == mcq["correct_answer"]
        and isinstance(first.get("why_correct"), str)
        and len(first["why_correct"].strip()) >= 15
        and isinstance(first.get("why_others_wrong"), str)
        and len(first["why_others_wrong"].strip()) >= 15
    )

    quote = first.get("supporting_quote", "")
    if not isinstance(quote, str):
        quote = ""
    quote = quote.strip()
    quote_words = quote.split()
    quote_is_valid = (
        8 <= len(quote_words) <= 35
        and bool(normalize_text(quote))
        and normalize_text(quote) in normalize_text(page_text)
    )

    # Evidence must not simply repeat the question/scenario. This catches
    # cases where a scenario is incorrectly presented as proof of its own answer.
    quote_question_similarity = SequenceMatcher(
        None, normalize_text(quote), normalize_text(mcq["question"])
    ).ratio() if quote else 1.0
    quote_is_not_question_copy = quote_question_similarity < 0.72
    correct_option = mcq["options"][mcq["correct_answer"]]
    quote_has_answer_anchor = evidence_has_answer_anchor(correct_option, quote)

    if (
        not first_ok
        or not quote_is_valid
        or not quote_is_not_question_copy
        or not quote_has_answer_anchor
    ):
        reason = first.get("reason", "The first semantic audit did not establish a unique, supported answer.")
        if not quote_is_valid:
            reason = f"{reason} The supporting quotation was not an exact 8-35 word match."
        if not quote_is_not_question_copy:
            reason = f"{reason} The evidence repeats the question/scenario instead of proving its answer."
        if not quote_has_answer_anchor:
            reason = (
                f"{reason} The evidence has no identifiable content-word link "
                "to the marked correct option."
            )
        raise ValueError(f"Answer verification rejected MCQ: {reason}")

    # Second audit is deliberately adversarial and does not rely on the
    # first review's ACCEPT decision. It tries to disprove the answer key.
    second_prompt = f"""
You are a DIFFERENT, skeptical examiner performing a final answer-key challenge.
Do not trust the previous review. Re-read the PDF passage and MCQ from scratch.
Your job is to FIND a reason the proposed correct answer might be wrong.

MCQ:
{mcq_json}

Proposed supporting quotation:
{quote}

PDF PASSAGE:
{passage}

Reject if any of these is true:
- The quote does not directly prove the complete meaning of the marked option.
- The quote only discusses the general topic.
- The quote repeats a scenario from the question instead of stating the rule
  that makes the answer correct.
- The explanation describes a different answer or contradicts the answer key.
- The correct option reverses the passage's meaning through negation or polarity
  (for example, "without restrictions" when the passage says "not unrestricted").
- Any distractor is also supported or cannot be ruled out from this passage.
- The question requires outside knowledge or assumptions.
- The evidence is not enough to identify one unique correct option.

Accept ONLY if you can point to the exact words in the quote that establish
the marked answer and the passage rules out all three distractors.
The quotation must contain at least one identifiable content term or clear
word-form of the correct option; a quote that only shares the broad topic is
not enough. A correct option may be a paraphrase, but the meaning must be entailed.
When uncertain, REJECT.

Return ONLY JSON:
{{
  "verdict": "ACCEPT or REJECT",
  "correct_answer": "A/B/C/D",
  "quote_directly_proves_answer": true,
  "explanation_matches_answer": true,
  "all_distractors_ruled_out": true,
  "question_answerable_from_passage": true,
  "proof": "Explain the exact link between quote and correct option.",
  "reason": "Brief reason"
}}
Use false for any uncertain boolean.
"""
    second = _run_semantic_audit(tokenizer, model, second_prompt, max_new_tokens=240)

    second_ok = (
        str(second.get("verdict", "")).strip().upper() == "ACCEPT"
        and str(second.get("correct_answer", "")).strip().upper()
            == mcq["correct_answer"]
        and second.get("quote_directly_proves_answer") is True
        and second.get("explanation_matches_answer") is True
        and second.get("all_distractors_ruled_out") is True
        and second.get("question_answerable_from_passage") is True
        and isinstance(second.get("proof"), str)
        and len(second["proof"].strip()) >= 15
    )

    if not second_ok:
        reason = second.get("reason", "The independent challenge audit could not confirm the answer.")
        raise ValueError(f"Final answer challenge rejected MCQ: {reason}")

    mcq["source_evidence"] = quote

def generate_one_mcq(tokenizer, model, page_text, page_number):
    prompt = f"""
You are an educational MCQ writer. Create exactly ONE medium-difficulty
multiple-choice question using ONLY the study material below.

Requirements:
- The question must test understanding, not just an obvious definition.
- Do not make it extremely easy or unnecessarily difficult.
- Provide exactly four plausible options labelled A, B, C and D.
- Make all four options clearly different in meaning; never make options
  that are minor rewordings or shortened versions of one another.
- Keep options similar in length and grammatical style where possible.
- Only one option must be correct; the other three must be believable but
  clearly incorrect according to the supplied study material.
- Avoid "all of the above" and "none of the above".
- Ask a medium-level understanding or application question, not a trivial
  definition question and not an obscure detail question.
- The explanation must clearly explain why the correct option is correct.
- The correct answer must be explicitly supported by the PDF passage.
- The evidence quotation must prove the specific correct answer, not just mention the topic.
- For scenario questions, quote the relevant rule or definition, not the scenario itself.
- Before returning the answer key, explain internally why each distractor is wrong
  according to the selected page. If the page does not rule out all three, do not
  create that question.
- Make sure the explanation describes the same concept as the correct option.
- Check every negation and polarity word. Never select an option that says
  "unrestricted" or "without restrictions" when the passage says "not unrestricted".
  The correct answer and explanation must agree with the source's meaning.
- For NOT/EXCEPT questions, compare all four options with the passage before choosing.
- Do not ask about a detail unless the selected page clearly contains its answer.
- The correct answer must be directly supported by the supplied passage.
- You MAY express the correct answer in clear, accurate wording; it does not
  have to repeat the PDF sentence word-for-word.
- Do not change the meaning or add facts that are not in the passage.
- Every distractor must be clearly incorrect according to that same passage.
- For NOT/EXCEPT questions, never mark an item as absent if the passage lists it.
- The evidence quotation must support the question AND its correct answer.
- The evidence quotation must clearly support the meaning of the correct option.
- Do not mix related concepts unless the passage explicitly connects them.
- source_evidence must be ONE short, exact, continuous quotation of 8-35
  words copied from the study material below. Do not include page headers,
  page numbers, bullets, or unrelated sentences. Do not rewrite or invent it.
- Do not include a page number in the JSON. The application records it.
- Return ONLY one valid JSON object. No Markdown and no extra text.

Required JSON structure:
{{
  "question": "Question text",
  "options": {{
    "A": "Option A",
    "B": "Option B",
    "C": "Option C",
    "D": "Option D"
  }},
  "correct_answer": "A",
  "explanation": "Explanation text",
  "source_evidence": "One exact short quotation of 8-35 words"
}}

STUDY MATERIAL:
{page_text[:9000]}
"""

    messages = [{"role": "user", "content": prompt}]

    try:
        chat_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        chat_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    inputs = tokenizer(
        chat_text,
        return_tensors="pt",
        truncation=True,
        max_length=10000,
    ).to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=400,
            do_sample=True,
            temperature=0.35,
            top_p=0.80,
            repetition_penalty=1.10,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True,
    )

    mcq = extract_json_object(response)
    valid, result = validate_mcq(mcq, page_text)

    if not valid:
        raise ValueError(result)

    # Independently review answer, distractors and explanation against the PDF.
    verify_mcq_semantics(tokenizer, model, page_text, result)

    result["page_number"] = page_number
    return result


def generate_quiz(tokenizer, model, selected_pages, page_texts, total_questions):
    quiz = []
    rejected_reasons = []
    seen_questions = set()

    # Allow several attempts per requested question so one weak model response
    # does not immediately reduce the final quiz size.
    max_attempts = total_questions * 10
    attempts = 0

    progress = st.progress(0)
    status = st.empty()

    readable_pages = [
        page for page in selected_pages if page_texts[page - 1].strip()
    ]

    if not readable_pages:
        progress.empty()
        status.empty()
        return quiz, ["None of the selected pages contains readable text."]

    while len(quiz) < total_questions and attempts < max_attempts:
        page_number = readable_pages[attempts % len(readable_pages)]
        page_text = page_texts[page_number - 1]
        attempts += 1

        status.write(
            f"Accepted {len(quiz)} of {total_questions} MCQs. "
            f"Checking attempt {attempts} of {max_attempts} "
            f"(PDF page {page_number})..."
        )

        try:
            mcq = generate_one_mcq(
                tokenizer,
                model,
                page_text,
                page_number,
            )

            normalized_question = normalize_text(mcq["question"])
            if normalized_question in seen_questions:
                raise ValueError("Duplicate question generated.")

            seen_questions.add(normalized_question)
            quiz.append(mcq)

        except Exception as exc:
            rejected_reasons.append(
                f"Attempt {attempts}, page {page_number}: {str(exc)}"
            )

        progress.progress(min(len(quiz) / total_questions, 1.0))

    status.empty()
    progress.empty()

    if len(quiz) < total_questions:
        rejected_reasons.append(
            f"Requested {total_questions} MCQs, but {len(quiz)} passed all checks "
            f"after {attempts} attempts. Try selecting more pages with readable text."
        )

    return quiz, rejected_reasons


# ---------------------------------------------------------
# PDF UPLOAD AND PAGE SELECTION
# ---------------------------------------------------------
uploaded_pdf = st.file_uploader(
    "Upload your study PDF",
    type=["pdf"],
    help="Choose a PDF file from your computer.",
)

if uploaded_pdf is not None:
    try:
        pdf_bytes = uploaded_pdf.getvalue()
        pdf_document = pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf",
        )

        total_pages = len(pdf_document)
        page_texts = [
            pdf_document.load_page(i).get_text("text")
            for i in range(total_pages)
        ]
        pdf_document.close()

        readable_pages = sum(1 for page in page_texts if page.strip())

        st.success(f"PDF uploaded successfully! Total pages: {total_pages}")
        st.info(f"Pages containing readable text: {readable_pages}")

        st.subheader("Select PDF Pages")

        selected_pages = st.multiselect(
            "Choose the pages for MCQ generation",
            options=list(range(1, total_pages + 1)),
            default=[1] if total_pages > 0 else [],
            help="You can select one or more pages.",
        )

        total_questions = st.number_input(
            "How many MCQs do you want?",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
        )

        if st.button("Generate MCQs", type="primary", use_container_width=True):
            if not selected_pages:
                st.warning("Please select at least one PDF page.")
            elif not any(page_texts[p - 1].strip() for p in selected_pages):
                st.error("The selected pages do not contain readable text.")
            else:
                try:
                    tokenizer, model = load_model()

                    with st.spinner("Generating and verifying your MCQs..."):
                        quiz, rejection_reasons = generate_quiz(
                            tokenizer,
                            model,
                            selected_pages,
                            page_texts,
                            int(total_questions),
                        )

                    st.session_state["generated_quiz"] = quiz
                    st.session_state["rejection_reasons"] = rejection_reasons
                    st.session_state["pdf_name"] = uploaded_pdf.name
                    st.session_state["submitted_answers"] = None

                    if quiz:
                        st.success(
                            f"Successfully generated {len(quiz)} "
                            f"verified MCQ(s)."
                        )
                    else:
                        st.error(
                            "No MCQs passed source verification. "
                            "Try selecting pages with more readable text."
                        )

                except Exception as exc:
                    st.error(f"Could not load the model or generate MCQs: {exc}")

    except Exception as exc:
        st.error(f"Could not read this PDF: {exc}")


# ---------------------------------------------------------
# QUIZ DISPLAY AND ANSWER SUBMISSION
# ---------------------------------------------------------
quiz = st.session_state.get("generated_quiz", [])

if quiz:
    st.divider()
    st.header("Your MCQ Quiz")
    st.write(
        f"PDF: **{st.session_state.get('pdf_name', 'Uploaded PDF')}**  "
        f"| Questions: **{len(quiz)}**"
    )

    with st.form("quiz_answer_form"):
        selected_answers = {}

        for index, mcq in enumerate(quiz):
            st.subheader(f"Question {index + 1}")
            st.write(mcq["question"])

            option_labels = [
                f"{key}. {mcq['options'][key]}"
                for key in ("A", "B", "C", "D")
            ]

            selected_label = st.radio(
                "Select your answer:",
                options=option_labels,
                index=None,
                key=f"answer_{index}",
            )

            selected_answers[index] = (
                selected_label[0] if selected_label else None
            )

            st.caption(f"Source PDF page: {mcq['page_number']}")
            st.divider()

        submitted = st.form_submit_button(
            "Submit Answers",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        st.session_state["submitted_answers"] = selected_answers

    submitted_answers = st.session_state.get("submitted_answers")

    if submitted_answers is not None:
        score = 0
        attempted = 0

        for index, mcq in enumerate(quiz):
            answer = submitted_answers.get(index)
            if answer is not None:
                attempted += 1
                if answer == mcq["correct_answer"]:
                    score += 1

        st.header("Quiz Results")
        st.metric(
            "Your Score",
            f"{score} / {len(quiz)}",
        )
        st.write(f"Attempted: {attempted} of {len(quiz)}")

        for index, mcq in enumerate(quiz):
            user_answer = submitted_answers.get(index)
            correct_answer = mcq["correct_answer"]

            st.subheader(f"Question {index + 1}")

            if user_answer is None:
                st.warning("Not attempted.")
            elif user_answer == correct_answer:
                st.success("Correct!")
            else:
                st.error("Incorrect.")

            st.write(f"**Correct answer:** {correct_answer}. {mcq['options'][correct_answer]}")

            if user_answer is not None:
                st.write(
                    f"**Your answer:** {user_answer}. "
                    f"{mcq['options'][user_answer]}"
                )

            st.write(f"**Explanation:** {mcq['explanation']}")
            st.write(f"**Source page:** {mcq['page_number']}")
            st.write(f"**Source evidence:** “{mcq['source_evidence']}”")
            st.divider()

    rejection_reasons = st.session_state.get("rejection_reasons", [])
    if rejection_reasons:
        with st.expander("Generation validation details"):
            for reason in rejection_reasons:
                st.write(f"- {reason}")


st.caption(
    "Balanced verification: source quotations must match the PDF exactly, while correct answers may be accurate paraphrases. "
    "Two adversarial Qwen reviews check the answer, evidence, distractors and explanation, with an additional contradiction check. "
    "AI verification cannot guarantee perfect accuracy. "
    "Review generated questions before formal assessment."
)
