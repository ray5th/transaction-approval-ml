from src.nlp.text_preprocessor import TextPreprocessor


def test_clean_lowercases():
    p = TextPreprocessor()
    assert p.clean("HELLO WORLD") == "hello world"


def test_clean_strips_special_chars():
    p = TextPreprocessor()
    assert p.clean("café & shop!") == "cafe shop"


def test_clean_collapses_whitespace():
    p = TextPreprocessor()
    assert p.clean("  hello   world  ") == "hello world"


def test_build_transaction_text_uses_sep():
    p = TextPreprocessor()
    result = p.build_transaction_text("Amazon", "online purchase")
    assert "[SEP]" in result
    assert "amazon" in result
    assert "online purchase" in result


def test_clean_batch():
    p = TextPreprocessor()
    results = p.clean_batch(["Hello", "WORLD"])
    assert results == ["hello", "world"]


def test_build_batch():
    p = TextPreprocessor()
    results = p.build_batch(["Amazon", "Shopify"], ["electronics", "clothing"])
    assert len(results) == 2
    assert all("[SEP]" in r for r in results)
