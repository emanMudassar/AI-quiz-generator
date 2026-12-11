
import streamlit as st
import pymupdf
import requests

st.set_page_config(
    page_title="AI-Powered Quiz Generator",
    page_icon="📝",
    layout="wide"
)

st.title("📝 AI-Powered Quiz Generator")
st.caption(
    "Upload a study PDF, select pages and generate medium-difficulty "
    "MCQs using your fine-tuned Qwen model."
)

# The model runs in Google Colab. Streamlit Cloud only sends requests to it.
try:
    API_URL = st.secrets["API_URL"].rstrip("/")
except Exception:
    API_URL = ""

# ---------------------------------------------------------
# API CONNECTION
# ---------------------------------------------------------
with st.sidebar:
    st.header("Backend connection")

    if API_URL:
        st.success("API URL is configured.")

        if st.button("Check GPU API connection", use_container_width=True):
            try:
                health_response = requests.get(
                    f"{API_URL}/health",
                    headers={
                        "ngrok-skip-browser-warning": "true"
                    },
                    timeout=30
                )

                health_response.raise_for_status()
                health_data = health_response.json()

                st.success("Colab API is reachable.")
                st.json(health_data)

            except requests.RequestException as exc:
                st.error(f"Could not reach the Colab API: {exc}")

    else:
        st.error("API_URL is not configured in Streamlit Secrets.")
        st.caption(
            "Add API_URL = your public Colab tunnel URL "
            "in Streamlit Cloud → App → Settings → Secrets."
        )

# ---------------------------------------------------------
# PDF UPLOAD AND PAGE SELECTION
# ---------------------------------------------------------
uploaded_pdf = st.file_uploader(
    "Upload your study PDF",
    type=["pdf"],
    help="Choose a PDF file from your computer."
)

if uploaded_pdf is not None:
    try:
        pdf_bytes = uploaded_pdf.getvalue()
        pdf_document = pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        total_pages = len(pdf_document)

        page_texts = [
            pdf_document.load_page(i).get_text("text")
            for i in range(total_pages)
        ]

        pdf_document.close()

        readable_pages = sum(
            1 for page in page_texts if page.strip()
        )

        st.success(
            f"PDF uploaded successfully! Total pages: {total_pages}"
        )

        st.info(
            f"Pages containing readable text: {readable_pages}"
        )

        st.subheader("Select PDF Pages")

        selected_pages = st.multiselect(
            "Choose the pages for MCQ generation",
            options=list(range(1, total_pages + 1)),
            default=[1] if total_pages > 0 else [],
            help="You can select one or more pages."
        )

        total_questions = st.number_input(
            "How many MCQs do you want?",
            min_value=1,
            max_value=20,
            value=5,
            step=1
        )

        if st.button(
            "Generate MCQs",
            type="primary",
            use_container_width=True
        ):

            if not selected_pages:
                st.warning("Please select at least one PDF page.")

            elif len(selected_pages) > 50:
                st.warning("Please select no more than 50 pages.")

            elif not any(
                page_texts[p - 1].strip()
                for p in selected_pages
            ):
                st.error(
                    "The selected pages do not contain readable text."
                )

            elif not API_URL:
                st.error(
                    "API_URL is missing. Configure it in "
                    "Streamlit Cloud Secrets."
                )

            else:
                pages_payload = [
                    {
                        "page_number": int(page_number),
                        "text": page_texts[page_number - 1]
                    }
                    for page_number in selected_pages
                    if page_texts[page_number - 1].strip()
                ]

                payload = {
                    "pages": pages_payload,
                    "total_questions": int(total_questions)
                }

                try:
                    with st.spinner(
                        "Sending selected PDF pages to the Colab GPU. "
                        "MCQ generation and verification may take "
                        "a few minutes..."
                    ):

                        response = requests.post(
                            f"{API_URL}/generate-quiz",
                            json=payload,
                            headers={
                                "ngrok-skip-browser-warning": "true"
                            },
                            timeout=(30, 1800)
                        )

                    if not response.ok:

                        try:
                            detail = response.json()
                        except ValueError:
                            detail = response.text

                        st.error(
                            f"GPU API returned HTTP "
                            f"{response.status_code}: {detail}"
                        )

                    else:
                        result = response.json()
                        quiz = result.get("quiz", [])

                        st.session_state["generated_quiz"] = quiz

                        st.session_state["rejection_reasons"] = (
                            result.get("rejected_reasons", [])
                        )

                        st.session_state["pdf_name"] = uploaded_pdf.name

                        st.session_state["submitted_answers"] = None

                        if quiz:

                            st.success(
                                f"Generated {len(quiz)} MCQ(s) successfully."
                            )

                            if len(quiz) < int(total_questions):
                                st.warning(
                                    f"You requested {int(total_questions)} "
                                    f"questions, but the model verified "
                                    f"{len(quiz)}."
                                )

                        else:
                            st.error(
                                "The API did not return any verified MCQs. "
                                "Check the rejection details below."
                            )

                            if result.get("rejected_reasons"):
                                with st.expander(
                                    "Why were MCQs rejected?"
                                ):
                                    for reason in result["rejected_reasons"]:
                                        st.write(f"- {reason}")

                except requests.Timeout:
                    st.error(
                        "The request timed out. The Colab GPU may still "
                        "be processing, or the public tunnel may have "
                        "disconnected. Check the Colab notebook before "
                        "trying again."
                    )

                except requests.RequestException as exc:
                    st.error(
                        f"Could not connect to the Colab GPU API: {exc}. "
                        "Check that the Colab runtime and public tunnel "
                        "are running."
                    )

                except ValueError:
                    st.error(
                        "The API returned a response that was not valid JSON."
                    )

    except Exception as exc:
        st.error(f"Could not read this PDF: {exc}")

# ---------------------------------------------------------
# QUIZ DISPLAY AND ANSWER SUBMISSION
# ---------------------------------------------------------
quiz = st.session_state.get("generated_quiz", [])


def get_options(mcq):

    raw_options = mcq.get("options", {})

    if isinstance(raw_options, list):
        return {
            key: str(value)
            for key, value in zip(
                ("A", "B", "C", "D"),
                raw_options
            )
        }

    if isinstance(raw_options, dict):
        return {
            key: str(raw_options.get(key, ""))
            for key in ("A", "B", "C", "D")
        }

    return {}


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

            options = get_options(mcq)

            st.subheader(f"Question {index + 1}")

            st.write(
                mcq.get(
                    "question",
                    "Question text unavailable."
                )
            )

            option_labels = [
                f"{key}. {options[key]}"
                for key in ("A", "B", "C", "D")
                if options.get(key)
            ]

            selected_label = st.radio(
                "Select your answer:",
                options=option_labels,
                index=None,
                key=f"answer_{index}"
            )

            selected_answers[index] = (
                selected_label[0] if selected_label else None
            )

            st.caption(
                f"Source PDF page: "
                f"{mcq.get('page_number', 'Not provided')}"
            )

            st.divider()

        submitted = st.form_submit_button(
            "Submit Answers",
            type="primary",
            use_container_width=True
        )

    if submitted:
        st.session_state["submitted_answers"] = selected_answers

    submitted_answers = st.session_state.get("submitted_answers")

    if submitted_answers is not None:

        score = 0
        attempted = 0

        for index, mcq in enumerate(quiz):

            answer = submitted_answers.get(index)

            correct_answer = str(
                mcq.get("correct_answer", "")
            ).strip().upper()

            if answer is not None:

                attempted += 1

                if answer == correct_answer:
                    score += 1

        st.header("Quiz Results")

        st.metric(
            "Your Score",
            f"{score} / {len(quiz)}"
        )

        st.write(
            f"Attempted: {attempted} of {len(quiz)}"
        )

        for index, mcq in enumerate(quiz):

            options = get_options(mcq)

            user_answer = submitted_answers.get(index)

            correct_answer = str(
                mcq.get("correct_answer", "")
            ).strip().upper()

            st.subheader(f"Question {index + 1}")

            if user_answer is None:
                st.warning("Not attempted.")

            elif user_answer == correct_answer:
                st.success("Correct!")

            else:
                st.error("Incorrect.")

            st.write(
                f"**Correct answer:** {correct_answer}. "
                f"{options.get(correct_answer, 'Not provided')}"
            )

            if user_answer is not None:
                st.write(
                    f"**Your answer:** {user_answer}. "
                    f"{options.get(user_answer, 'Not provided')}"
                )

            st.write(
                f"**Explanation:** "
                f"{mcq.get('explanation', 'Not provided')}"
            )

            st.write(
                f"**Source page:** "
                f"{mcq.get('page_number', 'Not provided')}"
            )

            st.write(
                f"**Source evidence:** "
                f"“{mcq.get('source_evidence', 'Not provided')}”"
            )

            st.divider()

    rejection_reasons = st.session_state.get(
        "rejection_reasons",
        []
    )

    if rejection_reasons:

        with st.expander("Generation validation details"):

            for reason in rejection_reasons:
                st.write(f"- {reason}")


st.caption(
    "The fine-tuned Qwen model and verification process run on the "
    "connected Colab GPU. Generated questions should be reviewed "
    "before formal assessment."
)
