"""
Text processing utilities
"""
from typing import Optional


class TextProcessor:
    """Utility functions for text processing"""
    
    @staticmethod
    def truncate_text(text: str, max_chars: int = 2000) -> str:
        """
        Truncate text to maximum characters
        
        Args:
            text: Input text
            max_chars: Maximum number of characters
        
        Returns:
            Truncated text
        """
        if len(text) <= max_chars:
            return text
        return text[:max_chars]
    
    @staticmethod
    def extract_percentage(text: str, percentage: float = 1.0) -> str:
        """
        Extract specified percentage of text from beginning
        
        Args:
            text: Input text
            percentage: Percentage to extract (0.0 to 1.0)
        
        Returns:
            Extracted text
        """
        if percentage >= 1.0:
            return text
        
        if percentage <= 0.0:
            return ""
        
        char_count = int(len(text) * percentage)
        return text[:char_count]
    
    @staticmethod
    def clean_whitespace(text: str) -> str:
        """
        Clean excessive whitespace from text
        
        Args:
            text: Input text
        
        Returns:
            Cleaned text
        """
        import re
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        # Replace multiple newlines with double newline
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        return text.strip()
    
    @staticmethod
    def remove_special_characters(text: str, keep_newlines: bool = True) -> str:
        """
        Remove special characters from text
        
        Args:
            text: Input text
            keep_newlines: Whether to preserve newline characters
        
        Returns:
            Cleaned text
        """
        import re
        if keep_newlines:
            # Keep alphanumeric, spaces, and newlines
            return re.sub(r'[^a-zA-Z0-9\s\n\räöüÄÖÜß]', '', text)
        else:
            # Keep only alphanumeric and spaces
            return re.sub(r'[^a-zA-Z0-9\s äöüÄÖÜß]', '', text)
    
    @staticmethod
    def validate_text(text: Optional[str]) -> bool:
        """
        Validate that text is not None, empty, or whitespace only
        
        Args:
            text: Text to validate
        
        Returns:
            True if text is valid
        """
        return text is not None and isinstance(text, str) and len(text.strip()) > 0
    
    @staticmethod
    def count_words(text: str) -> int:
        """Count words in text"""
        return len(text.split())
    
    @staticmethod
    def count_characters(text: str, include_whitespace: bool = True) -> int:
        """
        Count characters in text
        
        Args:
            text: Input text
            include_whitespace: Whether to count whitespace characters
        
        Returns:
            Character count
        """
        if include_whitespace:
            return len(text)
        else:
            return len(text.replace(' ', '').replace('\n', '').replace('\t', ''))
    
    @staticmethod
    def get_text_stats(text: str) -> dict:
        """
        Get statistics about text
        
        Args:
            text: Input text
        
        Returns:
            Dictionary with text statistics
        """
        return {
            'total_characters': len(text),
            'characters_no_whitespace': TextProcessor.count_characters(text, include_whitespace=False),
            'word_count': TextProcessor.count_words(text),
            'line_count': len(text.split('\n')),
            'is_valid': TextProcessor.validate_text(text)
        }
