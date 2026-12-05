"""Vercel Python serverless entrypoint delegating to the shared TutorHTTPHandler."""

from tutor.http_app import TutorHTTPHandler


class handler(TutorHTTPHandler):
    """Vercel serverless HTTP handler class."""
