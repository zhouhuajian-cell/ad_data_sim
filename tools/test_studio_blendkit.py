import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import studio_blendkit as bk


class BlendkitGatewayTests(unittest.TestCase):
    def test_untrusted_download_destinations_rejected(self):
        for url in ['http://assets.blendkit.com/file', 'https://localhost/a',
                    'https://assets.blendkit.com.evil.example/a', 'https://u:p@assets.blendkit.com/a']:
            with self.assertRaises(ValueError): bk._safe_url(url)

    def test_completed_download_reused_across_process_reload(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bk, 'ROOT', Path(tmp)), patch.object(bk, '_token', return_value=''):
            uid = 'cd91cd75-be50-4e2a-a58f-4b497c93328a'
            p = Path(tmp) / 'tasks' / ('a' * 32); p.mkdir(parents=True)
            bk.write_status(p, state='completed', asset_id=uid, created_at=1)
            self.assertEqual(bk.submit({'asset_id': uid})['task'], 'a' * 32)

    def test_api_failure_never_returns_request_credentials(self):
        import requests
        with patch.object(bk, '_token', return_value='dummy-test-credential'), patch.object(bk.requests, 'get', side_effect=requests.ConnectionError('private URL')):
            with self.assertRaisesRegex(RuntimeError, 'Blendkit') as e: bk._get('/search/')
            self.assertNotIn('credential', str(e.exception))
            self.assertNotIn('private', str(e.exception))

    def test_search_card_does_not_expose_download_urls(self):
        a = {'assetBaseId': 'cd91cd75-be50-4e2a-a58f-4b497c93328a', 'name': '<car>', 'assetType': 'model',
             'files': [{'fileType': 'blend', 'downloadUrl': 'private-signed-url', 'fileUploadSize': 50}]}
        result = bk._card(a)
        self.assertEqual(result['name'], '<car>')
        self.assertNotIn('signed', json.dumps(result))

    def test_task_traversal_rejected(self):
        with self.assertRaises(ValueError): bk.task_dir('../secret')


if __name__ == '__main__': unittest.main()
