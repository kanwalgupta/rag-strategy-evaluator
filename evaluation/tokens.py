# Counting tokens the way the generator reads them, for the text budget (GRADING_RULES section 6; DECISIONS 2026-10-14:
# the budget is counted with the generator's tokenizer). Generator: gpt-4o-mini, whose tokenizer is public (tiktoken).
GENERATOR = "gpt-4o-mini"


class GeneratorTokens:
    def __init__(self, model=GENERATOR):
        import tiktoken
        self.encoding = tiktoken.encoding_for_model(model)
        self.name = f"{model} ({self.encoding.name})"

    def count(self, text):
        return len(self.encoding.encode(text))

    def keep_end(self, text, n):
        """Number of characters covered by the first n whole tokens: the first n tokens are decoded and the result is
        accepted only if it is an exact prefix of `text`. If the last token splits a character (an emoji can be 2-3
        tokens), it is dropped until the decoded text is a clean prefix (tiktoken raises an error for a cut inside a
        character, which is caught too)."""
        ids = self.encoding.encode(text)[:n]
        while ids:
            try:
                prefix, _ = self.encoding.decode_with_offsets(ids)
            except UnicodeDecodeError:
                prefix = None
            if prefix is not None and text.startswith(prefix):
                return len(prefix)
            ids = ids[:-1]
        return 0
