"""
Amazon S3 / Floci-compatible Storage Client for Uploaded File Archival.
- When S3_BUCKET_NAME is empty, archival is gracefully skipped (local-only mode).
- When AWS_ENDPOINT_URL is set (e.g. http://localhost:4566 for Floci), uses path-style S3 addressing.
- On AWS EC2/ECS with AWS_ENDPOINT_URL unset, uses the attached IAM Role automatically.
"""

from pathlib import Path
from typing import Optional
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from src.config import settings
from src.core.logging import logger


def is_s3_enabled() -> bool:
    """Returns True if an S3 bucket is configured."""
    return bool(settings.S3_BUCKET_NAME and settings.S3_BUCKET_NAME.strip())


def _resolve_endpoint_url(raw_url: str) -> str:
    """Rewrites localhost/127.0.0.1 to host.docker.internal when running inside a Docker container."""
    url = raw_url.strip()
    if Path("/.dockerenv").exists() and ("localhost" in url or "127.0.0.1" in url):
        resolved = url.replace("localhost", "host.docker.internal").replace("127.0.0.1", "host.docker.internal")
        logger.info(f"[S3] Running inside Docker; resolved endpoint '{url}' -> '{resolved}'")
        return resolved
    return url


def get_s3_client():
    """Creates a boto3 S3 client configured for either AWS or a local Floci endpoint."""
    kwargs = {"region_name": settings.AWS_REGION}

    if settings.AWS_ENDPOINT_URL:
        kwargs["endpoint_url"] = _resolve_endpoint_url(settings.AWS_ENDPOINT_URL)
        kwargs["config"] = Config(s3={"addressing_style": "path"})
        kwargs["aws_access_key_id"] = settings.AWS_ACCESS_KEY_ID or "test"
        kwargs["aws_secret_access_key"] = settings.AWS_SECRET_ACCESS_KEY or "test"
    elif settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
        kwargs["aws_access_key_id"] = settings.AWS_ACCESS_KEY_ID
        kwargs["aws_secret_access_key"] = settings.AWS_SECRET_ACCESS_KEY

    return boto3.client("s3", **kwargs)


def ensure_bucket_exists(client, bucket_name: str) -> None:
    """Ensures the target S3 bucket exists, creating it automatically if missing."""
    try:
        client.head_bucket(Bucket=bucket_name)
    except ClientError as e:
        error_code = e.response.get("Error", {}).get("Code", "")
        if error_code in ("404", "NoSuchBucket", "NotFound"):
            create_kwargs = {"Bucket": bucket_name}
            if settings.AWS_REGION and settings.AWS_REGION != "us-east-1":
                create_kwargs["CreateBucketConfiguration"] = {"LocationConstraint": settings.AWS_REGION}
            client.create_bucket(**create_kwargs)
            logger.info(f"[S3] Created bucket '{bucket_name}' in region '{settings.AWS_REGION}'.")
        else:
            raise


def upload_file_to_s3(file_path: Path | str, key_prefix: str = "uploads") -> Optional[str]:
    """
    Uploads a file to the configured S3 bucket (or Floci emulator).
    Returns the s3:// URI on success, or None if S3 is disabled or upload fails.
    """
    if not is_s3_enabled():
        logger.debug("[S3] S3_BUCKET_NAME not configured. Skipping S3 archival.")
        return None

    path = Path(file_path)
    if not path.exists():
        logger.warning(f"[S3] File not found for upload: {path}")
        return None

    bucket = settings.S3_BUCKET_NAME.strip()
    clean_prefix = key_prefix.strip("/")
    object_key = f"{clean_prefix}/{path.name}" if clean_prefix else path.name

    try:
        client = get_s3_client()
        ensure_bucket_exists(client, bucket)
        client.upload_file(str(path), bucket, object_key)
        s3_uri = f"s3://{bucket}/{object_key}"
        logger.info(f"[S3] Archived '{path.name}' -> {s3_uri}")
        return s3_uri
    except Exception as e:
        logger.error(f"[S3] Failed to archive '{path.name}' to bucket '{bucket}': {e}", exc_info=True)
        return None
