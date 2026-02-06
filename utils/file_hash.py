import hashlib

def get_file_hash(file_bytes):
    return hashlib.md5(file_bytes).hexdigest()
