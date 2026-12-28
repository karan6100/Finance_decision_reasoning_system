from api.main import resolve_request_id

def test_keeps_safe_client_id():
    assert resolve_request_id("karan-test_1") == "karan-test_1"

def test_generates_id_when_missing():
    assert len(resolve_request_id(None)) == 12

def test_rejects_too_long_id():
    assert resolve_request_id("a" * 200) != "a" * 200

def test_rejects_newline_injection():
    assert "\n" not in resolve_request_id("abc\nFAKE LOG LINE")