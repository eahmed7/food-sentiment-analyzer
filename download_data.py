from datasets import load_dataset
import pandas as pd

print("Downloading MORE Yelp reviews for better confidence...")
print("This will take a bit longer but results will be better...")

# Increase from 5000 to 20000 reviews
dataset = load_dataset("yelp_review_full", split="train[:20000]")

df = pd.DataFrame(dataset)

print(f"Downloaded {len(df)} reviews!")

def map_sentiment(label):
    if label in [0, 1]:  # 1-2 stars
        return "negative"
    elif label in [3, 4]:  # 4-5 stars
        return "positive"
    else:
        return "neutral"

df['sentiment'] = df['label'].apply(map_sentiment)
df = df[df['sentiment'] != 'neutral']
df = df[['text', 'sentiment']]
df.columns = ['review', 'sentiment']

print(f"After filtering neutral: {len(df)} reviews")

# Balance dataset
positive = df[df['sentiment'] == 'positive']
negative = df[df['sentiment'] == 'negative']

min_count = min(len(positive), len(negative))
# Take up to 8000 of each (16000 total)
sample_size = min(min_count, 8000)
positive = positive.sample(n=sample_size, random_state=42)
negative = negative.sample(n=sample_size, random_state=42)

balanced_df = pd.concat([positive, negative]).sample(frac=1, random_state=42)
balanced_df.to_csv('data/reviews.csv', index=False)

print(f"\n✅ Success! Saved {len(balanced_df)} balanced reviews!")
print(f"   Positive: {len(positive)}")
print(f"   Negative: {len(negative)}")