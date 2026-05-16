from src.data.synthetic_generator import TransactionDataGenerator


def test_generate_shape():
    gen = TransactionDataGenerator(seed=0)
    df = gen.generate(n_samples=100)
    assert len(df) == 100


def test_generate_columns():
    gen = TransactionDataGenerator(seed=0)
    df = gen.generate(n_samples=50)
    required = {"transaction_id", "merchant_name", "description", "amount",
                "network", "issuer_id", "approved", "action"}
    assert required.issubset(df.columns)


def test_approved_is_binary():
    gen = TransactionDataGenerator(seed=0)
    df = gen.generate(n_samples=200)
    assert set(df["approved"].unique()).issubset({0, 1})


def test_fraud_corpus_length():
    gen = TransactionDataGenerator(seed=0)
    corpus = gen.generate_fraud_corpus(n_patterns=100)
    assert len(corpus) == 100
    assert all(isinstance(s, str) for s in corpus)
