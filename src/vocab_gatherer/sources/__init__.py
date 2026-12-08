"""Source ingestors for local documents and YouTube videos/channels."""

from vocab_gatherer.sources.local_folder import LocalFolderIngestor
from vocab_gatherer.sources.youtube import YouTubeIngestor

__all__ = ["LocalFolderIngestor", "YouTubeIngestor"]
