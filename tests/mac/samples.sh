# Sourced by check.sh or test-mac.sh after creating a temporary directory.
cache=${FAIRFORTH_CACHE:-$HOME/.cache/fairforth-k31/d76b8a7}
mkdir -p "$cache"
url=https://huggingface.co/maxkornstein/Fairforth-K3.1/resolve/d76b8a7015b32d186adf1753cc6931cf36ab4db1/Kimi-K3.1-Pro-B450-mmA-TVM10-00001-of-00011.gguf
# Each range covers the bank header, all 896 entries and masks, and expert 0.
fetch_prefix() {
    local file=$cache/$1 start=$2 bytes=$3 hash=$4 status
    if [[ ! -e $file ]]; then
        status=$(curl -fsSL --max-time 120 --max-filesize "$bytes" \
            --range "$start-$((start+bytes-1))" -w '%{http_code}' "$url" -o "$tmp/$1")
        [[ $status == 206 ]] || { echo "Expected HTTP 206 for $1" >&2; exit 1; }
        echo "$hash  $tmp/$1" | shasum -a 256 -c -
        mv "$tmp/$1" "$file"
    fi
    echo "$hash  $file" | shasum -a 256 -c -
}
fetch_prefix gate 1528517504 2222272 72eba128adbec87e4c4ad21541350cf71b19f236c751d45f55a90d94a1868a0d
fetch_prefix up   2796226880 2222272 7f614e6c50e7966813b589e9e5f3d0befe2e7bb553b54e234758ea4d339464f2
fetch_prefix down 4063936256 2955328 4e329876e71e3ebb538add2caff8ebc3e065705622a46ac1fcff2e022c29da9d
# Full-width expert 21. These checksums are the manifest's record hashes.
fetch_prefix full-gate 1558200512 2155648 2b42f36c8c9a6ebf1b0d7784a0ee22dfe51c5e924470f4f83b3ae0a78011dd9d
fetch_prefix full-up   2825909888 2155648 f97a8cc97fc360feacb26190d19d07f34b2d04551fd84ad37e6a25fde6e424a8
fetch_prefix full-down 4105102080 3013120 5e86d263d7cbbd5ed957794e1bd3b2fa0914f0e530b61444ccfd772afba21649
