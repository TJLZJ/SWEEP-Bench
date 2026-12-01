"""Curl transport for public asset servers that intermittently reset Python TLS."""
import subprocess
import time
import urllib.parse


def curl_get(url, timeout=180.0, retries=3, *, allowed_hosts):
    marker = b"\nSWEEP_CURL_RESPONSE_META\n"
    for _ in range(6):
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        assert parsed.scheme == "https" and any(
            host == allowed or host.endswith("." + allowed) for allowed in allowed_hosts
        ), url
        for attempt in range(retries):
            try:
                # A separate process discards any partial stdout on retry.
                # curl's internal retry cannot rewind a stdout pipe.
                response = subprocess.run([
                    "curl", "--fail", "--silent", "--show-error", "--max-time", str(int(timeout)),
                    "--proto", "=https", "--user-agent", "sweep-bench/1.0 research asset importer",
                    "--write-out", marker.decode()+"%{http_code}\n%{redirect_url}", url,
                ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
                break
            except subprocess.CalledProcessError:
                if attempt == retries-1:
                    raise
                time.sleep(1+attempt)
        body, metadata = response.stdout.rsplit(marker, 1)
        status, redirect = metadata.decode().split("\n", 1)
        if status == "200":
            return body, {}
        if status in {"301", "302", "303", "307", "308"} and redirect:
            url = urllib.parse.urljoin(url, redirect)
            continue
        raise RuntimeError(f"Unexpected HTTP status {status} for {url}")
    raise RuntimeError("Too many public-asset redirects")
