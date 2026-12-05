"""Run on a personal computer: pull training shards from the coordinator."""
import json
import os
import socket
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from distributed import train_shard

SERVER = os.environ['ENGINE_SERVER_URL'].rstrip('/')
TOKEN = os.environ['ENGINE_WORKER_TOKEN']
WORKER_ID = os.environ.get('ENGINE_WORKER_ID') or socket.gethostname()


def request(path, payload):
    body = json.dumps(payload).encode()
    req = Request(SERVER + path, body, {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + TOKEN})
    with urlopen(req, timeout=30) as response:
        return json.load(response)


if __name__ == '__main__':
    while True:
        try:
            job = request('/api/worker/claim', {'workerId': WORKER_ID}).get('job')
            if job:
                result = train_shard(job['samples'], job['initialWeights'], job['epochs'])
                request('/api/worker/complete', {'workerId': WORKER_ID, 'jobId': job['jobId'],
                                                  'attempt': job['attempt'], **result})
                print(f"completed {job['jobId']}: {result['sampleCount']} samples", flush=True)
            else:
                time.sleep(5)
        except (HTTPError, URLError, OSError, ValueError) as exc:
            print(f'worker error: {exc}', flush=True)
            time.sleep(10)
