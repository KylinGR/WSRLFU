from urllib.request import urlopen,Request
from html.parser import HTMLParser
import sys
class GoogleNames(HTMLParser):
 def __init__(self):super().__init__();self.rows=[]
 def handle_starttag(self,tag,attrs):
  a=dict(attrs)
  if 'data-id' in a and 'data-tooltip' in a: self.rows.append((a['data-id'], a['data-tooltip']))
def items(id):
 u='https://drive.google.com/drive/folders/'+id
 s=urlopen(Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=18).read().decode()
 ht=GoogleNames();ht.feed(s);return ht.rows
if __name__=='__main__':
 for i,n in items(sys.argv[1]):print(i,n)
