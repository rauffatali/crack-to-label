import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


class KartaViewEndpointTests(unittest.TestCase):
    def setUp(self):
        # Load the provider without the package's optional dotenv setup.
        source = Path(__file__).resolve().parents[2] / "collector" / "api" / "kartaview.py"
        spec = importlib.util.spec_from_file_location("kartaview", source)
        self.kartaview = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.kartaview)

    def test_public_search_and_download_use_verified_https(self):
        kartaview = self.kartaview
        image_url = "https://cdn.kartaview.org/example.jpg"
        search = Mock(status_code=200)
        search.json.return_value = {
            "status": {"apiCode": 600},
            "result": {
                "data": [
                    {"id": 12, "lat": 52.51655, "lng": 13.38355, "imageLthUrl": image_url}
                ]
            },
        }
        image = Mock(status_code=200, headers={"Content-Type": "image/jpeg"}, content=b"preview")

        with patch.object(kartaview.HTTP_SESSION, "request", side_effect=[search, image]) as request:
            photos = kartaview.search_photos_near_point(52.51655, 13.38355, radius=150)
            self.assertEqual([photo["id"] for photo in photos], [12])
            self.assertEqual(kartaview.download_image_bytes(photos[0]["thumb_url"]), b"preview")

        nearby, download = request.call_args_list
        self.assertEqual(nearby.kwargs["url"], "https://api.kartaview.org/2.0/photo/")
        self.assertEqual(download.kwargs["url"], image_url)
        self.assertNotIn("access_token", nearby.kwargs["params"])
        self.assertTrue(kartaview.HTTP_SESSION.verify)
        self.assertTrue(nearby.kwargs.get("verify", True))
        self.assertTrue(download.kwargs.get("verify", True))

    def test_skips_records_without_https_urls_and_tries_later_fields(self):
        direct_url = "https://storage13.openstreetcam.org/files/photo/{{sizeprefix}}/sample.jpg"
        cdn_url = "https://cdn.kartaview.org/example.jpg"
        search = Mock(status_code=200)
        search.json.return_value = {
            "status": {"apiCode": 600},
            "result": {"data": [
                {"id": 10, "filepath": "storage13/files/photo/sample.jpg"},
                {"id": 11, "imageLthUrl": "http://cdn.kartaview.org/sample.jpg"},
                {"id": 12, "imageLthUrl": "https:///missing-host.jpg"},
                {"id": 13, "imageLthUrl": "relative.jpg", "fileurl": direct_url},
                {"id": 14, "imageLthUrl": cdn_url, "fileurl": direct_url},
                {"id": 15, "imageLthUrl": "https://[malformed/sample.jpg"},
            ]},
        }

        with patch.object(self.kartaview.HTTP_SESSION, "request", return_value=search) as request:
            photos = self.kartaview.search_photos_near_point(52.51655, 13.38355, radius=150)

        self.assertEqual(
            [(photo["id"], photo["thumb_url"]) for photo in photos],
            [(13, direct_url.replace("{{sizeprefix}}", "lth")), (14, cdn_url)],
        )
        request.assert_called_once()
