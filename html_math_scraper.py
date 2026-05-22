"""
HTML to TXT scraper that extracts plain text and mathematical formulas (LaTeX).

This script parses HTML files containing MathJax-rendered mathematics and produces
clean text output where math formulas are represented in LaTeX notation.

Strategy:
- MathJax formulas are found in <script type="math/tex"> tags — we extract the LaTeX directly.
- The rendered MathJax spans (class="MathJax") are skipped since they're just visual rendering.
- Plain text from <p>, <li>, <span>, <em>, etc. is extracted normally.
- Inline math is wrapped with $...$ and display math with $$...$$.
"""

from bs4 import BeautifulSoup, NavigableString, Comment
import re
import sys
import os


def scrape_html_to_text(html_content: str) -> str:
    """
    Parse HTML with MathJax content and return clean text with LaTeX formulas.
    
    Args:
        html_content: Raw HTML string containing MathJax-rendered math.
    
    Returns:
        Clean text string with LaTeX math notation.
    """
    soup = BeautifulSoup(html_content, 'html.parser')

    # Step 1: Replace all <script type="math/tex"> with a placeholder that contains the LaTeX.
    # MathJax uses <script type="math/tex"> for inline and
    # <script type="math/tex; mode=display"> for display math.
    for script_tag in soup.find_all('script', attrs={'type': re.compile(r'math/tex')}):
        latex_content = script_tag.string.strip() if script_tag.string else ''
        script_type = script_tag.get('type', '')
        
        if 'mode=display' in script_type:
            # Display math (block-level equation)
            replacement = f'\n$${latex_content}$$\n'
        else:
            # Inline math
            replacement = f'${latex_content}$'
        
        script_tag.replace_with(replacement)

    # Step 2: Remove all MathJax rendered spans (they duplicate the formula visually).
    # These have classes like "MathJax", "MathJax_Preview", "MJX_Assistive_MathML"
    for rendered in soup.find_all('span', class_=re.compile(
            r'MathJax|MJX_Assistive_MathML|MathJax_Preview')):
        rendered.decompose()

    # Also remove any <nobr> tags that are part of MathJax rendering
    for nobr in soup.find_all('nobr', attrs={'aria-hidden': 'true'}):
        nobr.decompose()

    # Step 3: Extract text from the cleaned HTML.
    # We walk through the tree to handle block-level vs inline elements properly.
    block_elements = {
        'p', 'div', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
        'li', 'ol', 'ul', 'blockquote', 'pre', 'table', 'tr',
        'address', 'section', 'article'
    }

    lines = []
    
    def extract_text(element, depth=0):
        """Recursively extract text from an element."""
        if isinstance(element, Comment):
            return ''
        if isinstance(element, NavigableString):
            return str(element)
        
        if element.name is None:
            return ''

        # Skip hidden elements
        if element.get('aria-hidden') == 'true':
            return ''

        # Collect children text
        parts = []
        for child in element.children:
            parts.append(extract_text(child, depth + 1))
        
        text = ''.join(parts)
        
        # Add newlines around block elements
        if element.name in block_elements:
            text = '\n' + text.strip() + '\n'
        
        # Handle <br> tags
        if element.name == 'br':
            text = '\n'
        
        # Handle <em> / <i> — optional: wrap with emphasis markers
        # (keeping it plain for now)
        
        return text

    result = extract_text(soup)

    # Step 4: Clean up the output
    # Remove excessive blank lines
    result = re.sub(r'\n{3,}', '\n\n', result)
    # Remove leading/trailing whitespace on each line but preserve structure
    lines = result.split('\n')
    lines = [line.strip() for line in lines]
    result = '\n'.join(lines)
    # Remove leading/trailing blank lines
    result = result.strip()
    
    # Clean up spaces around math delimiters
    result = re.sub(r'\s+\$\$', '\n$$', result)
    result = re.sub(r'\$\$\s+', '$$\n', result)

    return result


def process_file(input_path: str, output_path: str = None):
    """
    Read an HTML file and write the extracted text to a .txt file.
    
    Args:
        input_path: Path to the input HTML file.
        output_path: Path to the output TXT file (default: same name with .txt extension).
    """
    if output_path is None:
        base, _ = os.path.splitext(input_path)
        output_path = base + '.txt'

    with open(input_path, 'r', encoding='utf-8') as f:
        html_content = f.read()

    text_output = scrape_html_to_text(html_content)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text_output)

    print(f"Extracted text saved to: {output_path}")
    return text_output


def main():
    if len(sys.argv) < 2:
        print("Usage: python html_math_scraper.py <input.html> [output.txt]")
        print("\nAlternatively, you can use it as a library:")
        print("  from html_math_scraper import scrape_html_to_text")
        print("  result = scrape_html_to_text(html_string)")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    process_file(input_path, output_path)


if __name__ == '__main__':
    main()
