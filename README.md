
# HR Candidate Profile Parser

Streamlit app that extracts structured data (name, email, education, skills, experience) from PDF resumes using Mistral-7B-Instruct and LangChain's StructuredOutputParser.

## Run
Requires a GPU.
```
pip install -r requirements.txt
streamlit run app.py

import subprocess
from pyngrok import ngrok

ngrok.set_auth_token("ADD_NGROK_TOKEN")
subprocess.Popen("streamlit run app.py --server.port 8501 --server.headless true > log.txt 2>&1", shell=True)
print(ngrok.connect(8501).public_url)
```

## Limitations
Scanned PDFs are not supported (no OCR). Model output should be reviewed before use.

## Demo
![Upload and parse](screenshots/upload.png)
![Extracted data](screenshots/results.png)

## Running on Kaggle
![Kaggle cell](screenshots/kaggle.png)
