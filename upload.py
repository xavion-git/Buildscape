import boto3
import os
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

AWS_ACCESS_KEY_ID     = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_DEFAULT_REGION    = os.getenv("AWS_DEFAULT_REGION")
S3_BUCKET_NAME        = os.getenv("S3_BUCKET_NAME")

s3 = boto3.client(
    "s3",
    aws_access_key_id=AWS_ACCESS_KEY_ID,
    aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    region_name=AWS_DEFAULT_REGION
)

def upload_photo(filepath):
    filename = os.path.basename(filepath)
    s3_key = f"captures/{filename}"

    print(f"Uploading {filename} to S3...")

    try:
        s3.upload_file(filepath, S3_BUCKET_NAME, s3_key)
        url = f"https://{S3_BUCKET_NAME}.s3.{AWS_DEFAULT_REGION}.amazonaws.com/{s3_key}"
        print(f"SUCCESS: {url}")
        return s3_key

    except Exception as e:
        print(f"FAILED: {e}")
        return None

def upload_all_captures():
    captures_dir = "captures"

    if not os.path.exists(captures_dir):
        print("No captures folder found")
        return

    photos = [f for f in os.listdir(captures_dir) if f.endswith(".jpg")]

    if not photos:
        print("No photos found in captures/")
        return

    print(f"Found {len(photos)} photo(s) to upload\n")

    for photo in photos:
        filepath = os.path.join(captures_dir, photo)
        upload_photo(filepath)

if __name__ == "__main__":
    upload_all_captures()