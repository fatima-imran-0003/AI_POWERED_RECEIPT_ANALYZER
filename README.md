AI Receipt Analyzer & Smart Budget Assistant

An intelligent system that extracts information from receipt images using Optical Character Recognition (OCR), converts it into structured expense data, categorizes spending, analyzes financial patterns, and generates AI-driven budgeting advice — all through an interactive Streamlit web application.

🚀 Features

📸 Upload receipt images and extract text using OCR (EasyOCR + OpenCV)

🧹 Image preprocessing for better text recognition

📊 Structured expense tables (items, prices, categories)

🧠 Automatic expense categorization

📈 Spending analysis with charts and summaries

🤖 AI-powered budgeting recommendations (GPT-2 local model)

🌐 Streamlit web interface for real-time interaction

🛠️ Technologies Used

Python

OpenCV (image processing)

EasyOCR (text extraction)

Pandas & NumPy (data handling)

Matplotlib (visualization)

Transformers (GPT-2 for AI advice)

Streamlit (web app interface)

📂 Project Structure
AI_receipt_analyzer/
│
├── app.py
├── requirements.txt
├── README.md
└── extracted_items.csv   (optional output)

⚙️ Installation

Clone the repository:

git clone https://github.com/yourusername/AI_receipt_analyzer.git
cd AI_receipt_analyzer


Install dependencies:

pip install -r requirements.txt


Run the Streamlit app:

streamlit run app.py

📊 How It Works

Upload a receipt image

Image preprocessing improves OCR accuracy

OCR extracts text from the receipt

Data is cleaned and structured into expense tables

Expenses are categorized automatically

Spending patterns are visualized

AI generates personalized budgeting advice

🔮 Future Improvements

Deep learning-based OCR for higher accuracy

Support for multiple receipts & monthly tracking

Automatic tax and total detection

AI-based smart expense categorization

Anomaly detection for unusual spending

User accounts & cloud deployment

📌 Example Use Cases

Personal expense tracking

Budget planning

Financial awareness

Small business receipt management

📜 License

This project is for educational purposes. You may modify and extend it freely.
