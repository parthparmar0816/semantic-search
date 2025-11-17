from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy import Column, Integer, String, Text, DateTime
import datetime

Base = declarative_base()

class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, index=True)
    filepath = Column(String)
    content = Column(Text)
    chunks = Column(Integer)
    tags = Column(String, default="")
    uploaded_at = Column(DateTime, default=datetime.datetime.utcnow)
