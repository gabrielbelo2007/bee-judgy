from judgy.cache import Cache


def result(status="ok"):
    return {"id": "abc", "status": status, "final_score": 7.0}


def test_roundtrip(tmp_path):
    cache = Cache(tmp_path, "v1")
    cache.put("abc", result())
    assert cache.get("abc")["final_score"] == 7.0


def test_error_results_are_not_cached(tmp_path):
    cache = Cache(tmp_path, "v1")
    cache.put("abc", result("error"))
    assert cache.get("abc") is None


def test_corrupt_cache_is_ignored(tmp_path):
    cache = Cache(tmp_path, "v1")
    cache.directory.mkdir(parents=True)
    (cache.directory / "abc.json").write_text("{not json", encoding="utf-8")
    assert cache.get("abc") is None
    cache.put("abc", result())
    assert cache.get("abc")["status"] == "ok"


def test_disabled_cache_writes_nothing(tmp_path):
    cache = Cache(tmp_path, "v1", enabled=False)
    cache.put("abc", result())
    assert not cache.directory.exists()


def test_versions_do_not_mix(tmp_path):
    Cache(tmp_path, "v1").put("abc", result())
    assert Cache(tmp_path, "v2").get("abc") is None
