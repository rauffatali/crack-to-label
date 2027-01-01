import importlib.util
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


class KartaViewEndpointTests(unittest.TestCase):
    def test_public_search_and_download_use_verified_https(self):
        # Load the provider without the package's optional dotenv setup.
        source = Path(__file__).resolve().parents[2] / "collector" / "api" / "kartaview.py"
        spec = importlib.util.spec_from_file_location("kartaview", source)
        kartaview = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kartaview)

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
