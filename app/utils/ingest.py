import os
import re
from docx import Document as DocxReader
from langchain_core.documents import Document as LangchainDocument
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentIngestor:
    def __init__(self, file_path: str):
        file_path = os.path.abspath(file_path)
        file_path = file_path.replace("\\", "/")
        self.file_path = file_path

    def load_document(self):
        ext = os.path.splitext(self.file_path)[1].lower()

        if os.path.getsize(self.file_path) == 0:
            raise ValueError("File is empty")

        if ext == ".pdf":
            loader = PyPDFLoader(self.file_path)
            return loader.load()

        elif ext == ".txt":
            return self._load_text_fallback()

        elif ext == ".docx":
            return self._load_docx_python()

        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def _load_text_fallback(self):
        encodings = ["utf-8", "utf-16", "latin-1", "cp1252"]
        for enc in encodings:
            try:
                loader = TextLoader(self.file_path, encoding=enc)
                return loader.load()
            except:
                continue
        raise ValueError("TXT encoding not supported")

    def _load_docx_python(self):
        try:
            doc = DocxReader(self.file_path)
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            full_text = "\n".join(paragraphs)
            return [LangchainDocument(page_content=full_text)]
        except Exception as e:
            raise ValueError(f"DOCX reading error: {str(e)}")

    def split_document(self, documents):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        return splitter.split_documents(documents)

    def ingest(self):
        documents = self.load_document()
        return self.split_document(documents)
