"""Unit tests for label -> tag-value formatting (no audio needed)."""

from essentia_autotagger.formatting import expand_genre, genre_values, mood_values


def test_expand_hierarchical_genre():
    assert expand_genre("Rock---Alternative Rock") == ["Rock", "Alternative Rock"]


def test_expand_leaf_only():
    assert expand_genre("Rock---Alternative Rock", leaf_only=True) == ["Alternative Rock"]


def test_expand_flat_genre():
    assert expand_genre("Jazz") == ["Jazz"]


def test_expand_strips_and_drops_empty():
    assert expand_genre("  Rock --- Alternative Rock ") == ["Rock", "Alternative Rock"]
    assert expand_genre("---") == []
    assert expand_genre("") == []


def test_genre_values_dedup_shared_parent_preserves_order():
    raw = ["Rock---Alternative Rock", "Rock---Indie Rock"]
    assert genre_values(raw) == ["Rock", "Alternative Rock", "Indie Rock"]


def test_genre_values_leaf_only():
    raw = ["Rock---Alternative Rock", "Electronic---House"]
    assert genre_values(raw, leaf_only=True) == ["Alternative Rock", "House"]


def test_mood_values_titlecase_and_dedup():
    assert mood_values(["happy", "melancholic", "happy"]) == ["Happy", "Melancholic"]


def test_mood_values_underscores():
    assert mood_values(["film_score"]) == ["Film Score"]


def test_genre_values_exclude_case_insensitive():
    raw = ["Rock---Alternative Rock", "Electronic---House"]
    assert genre_values(raw, exclude=["rock", "ELECTRONIC"]) == ["Alternative Rock", "House"]


def test_genre_values_limit_caps_output():
    raw = ["Rock---Alternative Rock", "Electronic---House"]
    assert genre_values(raw, limit=2) == ["Rock", "Alternative Rock"]


def test_genre_values_mapping_canonicalizes_and_merges():
    raw = ["Rock---Alternative Rock", "Rock---Indie Rock"]
    assert genre_values(raw, mapping={"alternative rock": "Alt", "indie rock": "Alt"}) == ["Rock", "Alt"]


def test_mood_values_exclude_and_limit():
    assert mood_values(["happy", "dark", "calm"], exclude=["DARK"]) == ["Happy", "Calm"]
    assert mood_values(["happy", "dark", "calm"], limit=2) == ["Happy", "Dark"]
