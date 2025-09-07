import os
import time
import io
import pickle
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# LangChain components
from langchain.prompts import PromptTemplate
from langchain.output_parsers import PydanticOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaLLM
from langchain_google_genai import ChatGoogleGenerativeAI
# Google service components
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

# Email components
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

# ==== Load .env and Validate ====
load_dotenv()

# --- Google Configuration ---
GOOGLE_DRIVE_FOLDER_ID = os.getenv("GOOGLE_DRIVE_FOLDER_ID")
GOOGLE_SHEETS_ID = os.getenv("GOOGLE_SHEETS_ID")
GOOGLE_CREDENTIALS_PATH = os.getenv("GOOGLE_CREDENTIALS_PATH")

# --- Email Configuration ---
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
RECIPIENT_EMAIL = os.getenv("RECIPIENT_EMAIL")
EMAIL_APP_PASSWORD = os.getenv("EMAIL_APP_PASSWORD")

# --- Application Configuration ---
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL")
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", 60))

# --- Validation ---
if not GOOGLE_DRIVE_FOLDER_ID: raise ValueError("❌ GOOGLE_DRIVE_FOLDER_ID is not set in .env")
if not GOOGLE_SHEETS_ID: raise ValueError("❌ GOOGLE_SHEETS_ID is not set in .env")
if not GOOGLE_CREDENTIALS_PATH: raise ValueError("❌ GOOGLE_CREDENTIALS_PATH is not set in .env")
if not SENDER_EMAIL: raise ValueError("❌ SENDER_EMAIL is not set in .env")
if not RECIPIENT_EMAIL: raise ValueError("❌ RECIPIENT_EMAIL is not set in .env")
if not EMAIL_APP_PASSWORD: raise ValueError("❌ EMAIL_APP_PASSWORD is not set in .env")
if not OLLAMA_MODEL: raise ValueError("❌ OLLAMA_MODEL is not set in .env")
# --- EDITED: Added validation for the Ollama Base URL ---
if not OLLAMA_BASE_URL: raise ValueError("❌ OLLAMA_BASE_URL is not set in .env")


# ==== Pydantic Models for Structured Data ====
class InvoiceData(BaseModel):
    """Pydantic model for holding extracted invoice data."""
    invoice_number: str = Field(description="The numbers of invoice")
    client_name: str = Field(description="The name of the client")
    client_email: str = Field(description="The email of the client")
    client_address: str = Field(description="The address of the client")
    client_phone: str = Field(description="The phone number of the client")
    total_amount: str = Field(description="The total amount of the invoice")
    invoice_date: str = Field(description="The date the invoice was sent")
    due_date: str = Field(description="The date the invoice is due")

class EmailContent(BaseModel):
    """Pydantic model for holding generated email content."""
    subject: str = Field(description="The subject line for the email")
    email: str = Field(description="The body content of the email")

# ==== Helper Functions ====
def setup_google_services(creds_path: str):
    """Initializes and returns Google Drive and Sheets service objects using a Service Account."""
    SCOPES = [
        "https://www.googleapis.com/auth/drive.readonly",
        "https://www.googleapis.com/auth/spreadsheets",
    ]
    try:
        creds = service_account.Credentials.from_service_account_file(
            creds_path, scopes=SCOPES
        )
    except FileNotFoundError:
        print(f"❌ Error: The credentials file was not found at '{creds_path}'")
        raise
    except Exception as e:
        print(f"❌ Error loading credentials from service account file: {e}")
        raise

    drive_service = build("drive", "v3", credentials=creds)
    sheets_service = build("sheets", "v4", credentials=creds)
    print("✅ Google Services authenticated successfully using Service Account.")
    return drive_service, sheets_service

# --- EDITED: This function now accepts the Ollama URL ---
def setup_langchain_components(ollama_model: str, ollama_base_url: str, google_sheets_id: str):
    """Initializes all LangChain models, parsers, and chains."""
    # LLMs
    # --- EDITED: Use the ollama_base_url variable to connect to the server ---
    ollama_llm = OllamaLLM(
        model=ollama_model,
        base_url=ollama_base_url
    )
    gemini_llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7)

    # Output Parsers
    invoice_parser = PydanticOutputParser(pydantic_object=InvoiceData)
    email_parser = PydanticOutputParser(pydantic_object=EmailContent)

    # Prompt Templates
    extraction_prompt = PromptTemplate(
        template="Extract the information from the following invoice text.\n{format_instructions}\n---\nInvoice Text:\n{text}",
        input_variables=["text"],
        partial_variables={"format_instructions": invoice_parser.get_format_instructions()},
    )
    email_prompt = PromptTemplate(
        template="""
        # OVERVIEW
        You are an email expert for Green Grass Corp named Greenie. You will receive invoice information.
        Your job is to notify the internal billing team that an invoice was received or sent.
        # EMAIL
        Inform the billing team of the invoice. Let them know we have also updated this in the Invoice database,
        and they can view it here: https://docs.google.com/spreadsheets/d/{google_sheets_id}/edit
        # INVOICE DETAILS
        - Invoice Number: {invoice_number}
        - Client Name: {client_name}
        - Total Amount: {total_amount}
        - Due Date: {due_date}
        # OUTPUT
        {format_instructions}
        Output the following parameters separately: - Subject - Email
        """,
        input_variables=["invoice_number", "client_name", "total_amount", "due_date"],
        partial_variables={
            "format_instructions": email_parser.get_format_instructions(),
            "google_sheets_id": google_sheets_id,
        },
    )

    # Use modern LCEL syntax to create chains
    extraction_chain = extraction_prompt | ollama_llm | invoice_parser
    email_chain = email_prompt | gemini_llm | email_parser
    
    print("✅ LangChain components initialized successfully.")
    return extraction_chain, email_chain

def extract_text_from_pdf(pdf_path: str) -> str:
    """Loads a PDF and extracts its text content."""
    try:
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        return "\n".join(doc.page_content for doc in documents)
    except Exception as e:
        print(f"Error extracting text from PDF: {e}")
        return ""

def process_single_file(file_path: str, extraction_chain, email_chain, sheets_service):
    """Runs a single PDF file through the entire processing workflow."""
    print(f"\nProcessing file: {os.path.basename(file_path)}...")

    # 1. Extract Text from PDF
    invoice_text = extract_text_from_pdf(file_path)
    if not invoice_text:
        print("Failed to extract text. Aborting.")
        return

    # 2. Extract Structured Data using Ollama
    try:
        invoice_data = extraction_chain.invoke({"text": invoice_text})
        print(f"✅ Successfully extracted data for: {invoice_data.client_name}")
    except Exception as e:
        print(f"❌ Failed to extract structured data from text: {e}")
        return

    # 3. Update Google Sheets
    try:
        sheet_values = [[
            invoice_data.invoice_number, invoice_data.client_name,
            invoice_data.client_email, invoice_data.client_address,
            invoice_data.client_phone, invoice_data.total_amount,
            invoice_data.invoice_date, invoice_data.due_date,
        ]]
        sheets_service.spreadsheets().values().append(
            spreadsheetId=GOOGLE_SHEETS_ID,
            range="Sheet1!A:H", valueInputOption="RAW", body={"values": sheet_values},
        ).execute()
        print("✅ Successfully updated Google Sheet.")
    except Exception as e:
        print(f"❌ Failed to update Google Sheets: {e}")
        return

    # 4. Generate Email Content using Gemini
    try:
        email_content = email_chain.invoke(invoice_data.dict())
        print("✅ Successfully generated email content.")
    except Exception as e:
        print(f"❌ Failed to generate email content: {e}")
        return

    # 5. Send Email Notification
    try:
        msg = MIMEMultipart()
        msg["From"] = SENDER_EMAIL
        msg["To"] = RECIPIENT_EMAIL
        msg["Subject"] = email_content.subject
        msg.attach(MIMEText(email_content.email, "plain"))

        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, EMAIL_APP_PASSWORD)
        server.send_message(msg)
        server.quit()
        print(f"✅ Email sent successfully to {RECIPIENT_EMAIL}.")
    except Exception as e:
        print(f"❌ Failed to send email: {e}")

# ==== Main Execution ====
def main():
    """Main function to set up and run the invoice processing monitor."""
    print("🚀 Starting Invoice Processing Service...")

    # Setup services and components
    drive_service, sheets_service = setup_google_services(GOOGLE_CREDENTIALS_PATH)
    
    # --- EDITED: Pass the OLLAMA_BASE_URL to the setup function ---
    extraction_chain, email_chain = setup_langchain_components(
        ollama_model=OLLAMA_MODEL,
        ollama_base_url=OLLAMA_BASE_URL,
        google_sheets_id=GOOGLE_SHEETS_ID
    )

    print(f"👀 Starting to monitor Google Drive folder...")
    print("-" * 40)
    processed_files = set()

    while True:
        try:
            # Search for PDF files in the specified folder
            results = drive_service.files().list(
                q=f"'{GOOGLE_DRIVE_FOLDER_ID}' in parents and mimeType='application/pdf' and trashed=false",
                fields="files(id, name)",
            ).execute()
            files = results.get("files", [])

            new_files_found = False
            for file in files:
                if file["id"] not in processed_files:
                    new_files_found = True
                    print(f"📄 New file detected: {file['name']} (ID: {file['id']})")

                    # Download the file
                    request = drive_service.files().get_media(fileId=file["id"])
                    fh = io.BytesIO()
                    downloader = MediaIoBaseDownload(fh, request)
                    done = False
                    while not done:
                        _, done = downloader.next_chunk()

                    # Save to a temporary local file and process
                    local_filename = f"temp_{file['name']}"
                    with open(local_filename, "wb") as f:
                        f.write(fh.getvalue())

                    process_single_file(local_filename, extraction_chain, email_chain, sheets_service)

                    # Clean up and mark as processed
                    os.remove(local_filename)
                    processed_files.add(file["id"])
                    print("-" * 40)

            if not new_files_found:
                print("...No new files found. Waiting...", end="\r")

            time.sleep(POLL_INTERVAL)

        except Exception as e:
            print(f"🚨 An error occurred during monitoring: {e}")
            time.sleep(POLL_INTERVAL)

if __name__ == "__main__":
    main()