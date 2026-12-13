class BuildError(Exception):
    """A build step failed; the message is what the user should read (compiler output etc.)."""
