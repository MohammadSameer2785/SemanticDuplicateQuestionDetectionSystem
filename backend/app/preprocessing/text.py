import re
import string
from typing import List
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import spacy


class TextPreprocessor:
    """Text preprocessing for question pairs."""
    
    def __init__(self, use_spacy: bool = False):
        """
        Initialize the preprocessor.
        
        Args:
            use_spacy: Whether to use spaCy for preprocessing
        """
        self.use_spacy = use_spacy
        self.lemmatizer = WordNetLemmatizer()
        
        # Download NLTK data if not present
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)
        
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet', quiet=True)
        
        self.stop_words = set(stopwords.words('english'))
        
        if use_spacy:
            try:
                self.nlp = spacy.load('en_core_web_sm')
            except OSError:
                print("spaCy model not found. Install with: python -m spacy download en_core_web_sm")
                self.nlp = None
                self.use_spacy = False
    
    def clean_text(self, text: str) -> str:
        """
        Clean text by removing special characters and extra spaces.
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        if self.use_spacy and self.nlp:
            doc = self.nlp(text)
            return [token.text for token in doc]
        else:
            return word_tokenize(text)
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from tokens.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of tokens without stopwords
        """
        return [token for token in tokens if token not in self.stop_words]
    
    def lemmatize(self, tokens: List[str]) -> List[str]:
        """
        Lemmatize tokens.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of lemmatized tokens
        """
        if self.use_spacy and self.nlp:
            text = ' '.join(tokens)
            doc = self.nlp(text)
            return [token.lemma_ for token in doc]
        else:
            return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess(self, text: str, 
                   clean: bool = True,
                   tokenize: bool = True,
                   remove_stops: bool = True,
                   lemmatize: bool = True) -> str:
        """
        Full preprocessing pipeline.
        
        Args:
            text: Input text
            clean: Whether to clean text
            tokenize: Whether to tokenize
            remove_stops: Whether to remove stopwords
            lemmatize: Whether to lemmatize
            
        Returns:
            Preprocessed text
        """
        if clean:
            text = self.clean_text(text)
        
        if tokenize:
            tokens = self.tokenize(text)
            
            if remove_stops:
                tokens = self.remove_stopwords(tokens)
            
            if lemmatize:
                tokens = self.lemmatize(tokens)
            
            text = ' '.join(tokens)
        
        return text
    
    def preprocess_batch(self, texts: List[str], **kwargs) -> List[str]:
        """
        Preprocess a batch of texts.
        
        Args:
            texts: List of input texts
            **kwargs: Additional arguments for preprocess
            
        Returns:
            List of preprocessed texts
        """
        return [self.preprocess(text, **kwargs) for text in texts]
