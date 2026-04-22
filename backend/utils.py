def extract_text(content_bytes: bytes) -> str:
   
    try:
        return content_bytes.decode('utf-8')
    except UnicodeDecodeError:
        raise ValueError("Invalid encoding. Only UTF-8 text files are accepted.")
