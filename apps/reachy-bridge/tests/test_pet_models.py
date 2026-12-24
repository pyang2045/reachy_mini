from pet.models import fetch


def test_downloads_never_send_a_saved_login(monkeypatch, tmp_path):
    seen = {}

    def download(repo, **options):
        seen.update(options, repo=repo)
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)

    assert fetch("mlx-community/some-model") == tmp_path
    assert seen["token"] is False


def test_a_local_folder_is_used_as_it_is(monkeypatch, tmp_path):
    monkeypatch.setattr("huggingface_hub.snapshot_download", None)

    assert fetch(str(tmp_path)) == tmp_path
