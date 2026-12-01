"""Pure-Python TFRecord / tf.train.Example reader (no TensorFlow).

Record framing: uint64 length, uint32 crc(length), payload, uint32 crc(payload).
Example.features(1) -> Features.feature(1) repeated entry {key(1) string, value(2) Feature};
Feature = bytes_list(1) | float_list(2) | int64_list(3), each wrapping repeated value(1).
CRCs are not verified (masked crc32c); lengths are checked against the file size.
"""
import struct


def _varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1
        r |= (c & 0x7F) << s
        if not c & 0x80:
            return r, i
        s += 7


def _fields(b):
    i, n = 0, len(b)
    while i < n:
        tag, i = _varint(b, i)
        f, wt = tag >> 3, tag & 7
        if wt == 0:
            v, i = _varint(b, i)
        elif wt == 2:
            l, i = _varint(b, i)
            v = b[i:i + l]; i += l
        elif wt == 1:
            v = b[i:i + 8]; i += 8
        elif wt == 5:
            v = b[i:i + 4]; i += 4
        else:
            raise ValueError(f"wire type {wt}")
        yield f, wt, v


def _feature(b):
    for f, wt, v in _fields(b):
        if f == 1:      # bytes_list
            return [x for ff, _, x in _fields(v) if ff == 1]
        if f == 2:      # float_list (packed or repeated)
            out = []
            for ff, w2, x in _fields(v):
                if ff == 1:
                    out += list(struct.unpack('<%df' % (len(x) // 4), x)) if w2 == 2 else [struct.unpack('<f', x)[0]]
            return out
        if f == 3:      # int64_list (packed or repeated)
            out = []
            for ff, w2, x in _fields(v):
                if ff == 1:
                    if w2 == 2:
                        j = 0
                        while j < len(x):
                            val, j = _varint(x, j)
                            out.append(val - (1 << 64) if val >= 1 << 63 else val)
                    else:
                        out.append(x - (1 << 64) if x >= 1 << 63 else x)
            return out
    return []


def parse_example(payload):
    d = {}
    for f, _, feats in _fields(payload):
        if f != 1:
            continue
        for f2, _, entry in _fields(feats):
            if f2 != 1:
                continue
            key = val = None
            for f3, _, x in _fields(entry):
                if f3 == 1:
                    key = bytes(x).decode()
                elif f3 == 2:
                    val = _feature(x)
            d[key] = val
    return d


def read_records(path):
    with open(path, 'rb') as fh:
        data = fh.read()
    i, n = 0, len(data)
    while i < n:
        (l,) = struct.unpack('<Q', data[i:i + 8]); i += 12
        payload = data[i:i + l]; i += l + 4
        assert len(payload) == l, 'truncated record'
        yield parse_example(payload)


def load_all(path):
    return list(read_records(path))
