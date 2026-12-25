import json

import pdfplumber
import streamlit as st
import torch
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser
from langchain_core.prompts import PromptTemplate
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"

# Same schema and prompt as the notebook
schemas = [
    ResponseSchema(name="full_name", description="The candidate's full name (string)."),
    ResponseSchema(name="email", description="The candidate's email address (string)."),
    ResponseSchema(name="education", description="A JSON list of objects, each with the keys: degree (string), institution (string), year (integer)."),
    ResponseSchema(name="skills", description="A JSON list of skills, each skill is a string."),
    ResponseSchema(name="experience", description="A JSON list of objects, each with the keys: role (string), company (string), years (string, e.g. 2020-2023 or 2023-Present)."),
]
output_parser = StructuredOutputParser.from_response_schemas(schemas)

prompt_template = PromptTemplate.from_template("""
You are a smart HR assistant that parses a resume snippet into structured data.

Extract the candidate's full name, email, education, skills and experience.
Keep education and experience as lists of objects, and skills as a list of strings.
If a value is missing, use null or an empty list. Do not invent information.

Respond ONLY in JSON format as follows:
{format_instructions}

Now parse the following resume:
\"{resume_text}\"
""")


@st.cache_resource(show_spinner="Loading the model (first run only)...")
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float16, device_map="auto"
    ).eval()
    return tokenizer, model


def extract_pdf_text(file):
    with pdfplumber.open(file) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages).strip()


def generate_text(prompt, max_new_tokens=1500):
    tokenizer, model = load_model()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,  # extraction should be repeatable
            pad_token_id=tokenizer.eos_token_id,
        )
    # Decode only the answer, not the prompt
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def parse_resume(resume_text):
    prompt = prompt_template.format(
        resume_text=resume_text,
        format_instructions=output_parser.get_format_instructions(),
    )
    response = generate_text(prompt)
    try:
        return output_parser.parse(response), response
    except Exception:
        return None, response


def show_result(data):
    st.subheader(data.get("full_name") or "Name not found")
    st.write(data.get("email") or "Email not found")

    for title, key in [("Experience", "experience"), ("Education", "education")]:
        st.markdown(f"#### {title}")
        if data.get(key):
            st.dataframe(data[key], use_container_width=True, hide_index=True)
        else:
            st.caption("Nothing found")

    st.markdown("#### Skills")
    skills = data.get("skills") or []
    st.write(" · ".join(map(str, skills)) if skills else "Nothing found")

    st.download_button(
        "Download JSON",
        json.dumps(data, indent=2, ensure_ascii=False),
        file_name="candidate.json",
        mime="application/json",
    )


st.set_page_config(page_title="HR Candidate Profile Parser")
st.title("HR Candidate Profile Parser")

uploaded = st.file_uploader("Upload a resume (PDF)", type="pdf")

if uploaded:
    # Forget the old result when a different file is uploaded
    if st.session_state.get("file_id") != uploaded.file_id:
        st.session_state.file_id = uploaded.file_id
        st.session_state.pop("result", None)

    try:
        text = extract_pdf_text(uploaded)
    except Exception as e:
        st.error(f"Could not read this PDF: {e}")
        st.stop()

    if not text:
        st.error("No text found. This looks like a scanned PDF, which needs OCR.")
        st.stop()

    with st.expander("Extracted text"):
        st.text(text)

    if st.button("Parse resume", type="primary"):
        with st.spinner("Parsing..."):
            st.session_state.result = parse_resume(text)

    if "result" in st.session_state:
        data, raw = st.session_state.result
        if data is None:
            st.error("The model did not return valid JSON. Raw output is below.")
            st.code(raw)
        else:
            show_result(data)
