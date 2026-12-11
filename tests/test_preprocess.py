from docrouter.preprocess import clean_text


def test_matches_training_cleaning():
    assert clean_text("<p>Invoice  No 4521 &amp; total</p>\n www.shop.com") == "invoice no 0 & total"


def test_handles_none():
    assert clean_text(None) == ""
