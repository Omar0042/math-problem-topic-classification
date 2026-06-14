from pylatexenc.latex2text import LatexNodes2Text
import re

def clean_math_data(text_series):
    # Convert LaTeX to plain text
    converter = LatexNodes2Text()
    
    # Apply conversion to each element in the series
    text_series = text_series.apply(lambda x: process_text(x, converter) if isinstance(x, str) else x)
    
    return text_series

def process_text(text, converter):
    # Extract URLs and save them
    url_placeholders = {}
    
    def replace_url(match):
        url = match.group(0)
        placeholder = f"URL_PLACEHOLDER_{len(url_placeholders)}"
        url_placeholders[placeholder] = url
        return placeholder
    
    # Find and replace URLs with placeholders (both in markdown and plain format)
    text = re.sub(r'!\[\]\((https?://[^)]+)\)', replace_url, text)
    text = re.sub(r'(https?://\S+)', replace_url, text)
    
    # Convert LaTeX to plain text
    text = converter.latex_to_text(text)
    
    # Restore URLs
    for placeholder, url in url_placeholders.items():
        text = text.replace(placeholder, url)
    
    # Remove just ![] from image links if any remain
    text = re.sub(r'!\[\]', '', text)
    
    # Remove newlines and normalize spaces
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()