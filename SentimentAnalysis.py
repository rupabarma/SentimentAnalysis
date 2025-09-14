from transformers import  pipeline
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# Load a pre-trained sentiment analysis model
# The default model is 'distilbert-base-uncased-finetuned-sst-2-english'
tokenizer = DistilBertTokenizer.from_pretrained("distilbert/distilbert-base-uncased-finetuned-sst-2-english")
model = DistilBertForSequenceClassification.from_pretrained("distilbert/distilbert-base-uncased-finetuned-sst-2-english")

get_sentiment = pipeline("sentiment-analysis", model = model, tokenizer = tokenizer)

#Analyse a single sentence
text = str(input("Enter your feeling: "))

sentiment_is = get_sentiment(text)
label = sentiment_is[0]['label']

if(label == 'POSITIVE'):
    print("Your sentiment is POSITIVE")
else:
    print("Your sentiment is NEGATIVE")


# print(f"Text: '{text}' \nSentiment: {sentiment_is}")