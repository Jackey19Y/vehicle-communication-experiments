import struct
from smarts.waymo.waymo_open_dataset.protos.scenario_pb2 import Scenario

def crc(b):
    v=0xffffffff
    for n in b:
        v^=n
        for _ in range(8):
            v=(v>>1)^(0x82f63b78 if v&1 else 0)
    v^=0xffffffff
    return struct.pack('<I',(((v>>15)|(v<<17))+0xa282ead8)&0xffffffff)

def prepare(root):
    dst=root/'scene'/'adapted.tfrecord'
    if dst.exists():return str(dst)
    raw=(root/'motion_data_one_scenario.tfrecord').read_bytes()
    assert crc(raw[12:-4])==raw[-4:]
    s=Scenario.FromString(raw[12:-4])
    lanes={f.id:f.lane for f in s.map_features if f.HasField('lane')}
    p=lanes[529].polyline[0]
    a,b=lanes[544].polyline[-2:]
    lanes[529].polyline.add(x=p.x+b.x-a.x,y=p.y+b.y-a.y,z=p.z)
    body=s.SerializeToString()
    size=struct.pack('<Q',len(body))
    dst.write_bytes(size+crc(size)+body+crc(body))
    return str(dst)
