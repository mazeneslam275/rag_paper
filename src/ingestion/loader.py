import fitz  # pymupdf
import re
from pathlib import Path
from typing import List, Dict, Any

def clean_text(text: str) -> str:
    """تنظيف النص من المسافات والأسطر الزائدة"""
    # إزالة الأسطر الفارغة المتكررة
    text = re.sub(r'\n\s*\n', '\n', text)
    # توحيد المسافات
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> List[str]:
    """تقسيم النص إلى أجزاء متداخلة مع الحفاظ على نهاية الكلمات"""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        
        # محاولة القص عند نهاية جملة أو مسافة بدل قطع الكلمة في النص
        if end < len(text):
            last_period = text.rfind('.', start, end)
            last_space = text.rfind(' ', start, end)
            if last_period != -1 and last_period > start + chunk_size // 2:
                end = last_period + 1
            elif last_space != -1:
                end = last_space
                
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        start = end - overlap
        if start >= len(text) or end == len(text):
            break
            
    return chunks

def load_and_chunk_pdfs(papers_dir: Path, chunk_size: int = 800, overlap: int = 150) -> List[Dict[str, Any]]:
    """قراءة كل ملفات الـ PDF وتقسيمها مع حفظ الـ Metadata للـ Citations"""
    all_chunks = []
    pdf_files = list(papers_dir.glob("*.pdf"))
    
    if not pdf_files:
        raise FileNotFoundError(f"مفيش ملفات PDF في الفولدر: {papers_dir}")
        
    print(f"Found {len(pdf_files)} PDF files. Processing...")
    
    for pdf_path in pdf_files:
        doc = fitz.open(pdf_path)
        file_name = pdf_path.name
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            raw_text = page.get_text("text")
            cleaned_text = clean_text(raw_text)
            
            if not cleaned_text:
                continue
                
            # تقسيم نص الصفحة لـ Chunks
            page_chunks = chunk_text(cleaned_text, chunk_size=chunk_size, overlap=overlap)
            
            for idx, chunk_content in enumerate(page_chunks):
                chunk_id = f"{pdf_path.stem}_p{page_num + 1}_c{idx}"
                all_chunks.append({
                    "id": chunk_id,
                    "text": chunk_content,
                    "metadata": {
                        "source": file_name,
                        "page": page_num + 1,  # أرقام الصفحات تبدأ من 1
                        "chunk_index": idx
                    }
                })
                
        doc.close()
        
    print(f"Total chunks created: {len(all_chunks)}")
    return all_chunks

    