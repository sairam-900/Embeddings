from google import genai

client = genai.Client(api_key="YOUR_API_KEY")
response = client.models.embed_content(
    model="text-embedding-004",
    contents="NLP is a core part of artificial intelligence"
)

embedding = response
print(embedding)