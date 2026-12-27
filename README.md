<a id="zh"></a>

# �亣 VisualOcean

**���������ֵ��Ӿ������������**

�亣ͨ�� MCP ���������֣���д����ǰ�ṩ��ɫ�����ʡ������ϵ���ռ䲼�ֺ͹�ͼ������Ӿ�ָ�����������ڱ���������������ı�����ֱ�д��

[English](README.en.md) �� [Դ�벿��](#quickstart-zh) �� [MCP ����](#mcp-zh) �� [�Ӿ�����Ŀ¼](docs/CHARACTERS.md) �� [����](LICENSE)

## ��ǰ״̬�벿����

��ǰ�����汾ֻ�Ǽ�����֤�棬������֤��������������Ϊ�ⲿ�Ӿ������ṩ��ģ�͡���һ�������н�����ܵ�ģ�͡������Ӿ����úͲ���ʽӰ�죬������Ϊ�ձ����ܽ��ۣ�Ҳ����������������ŵ��

����ҳ�е� Windows һ�������������ݺ���ʾ��;������Ϊ�Ƽ���װ·��������Ŀ����Ȥ�Ŀ����ߣ������Դ�����в��𣬲����д��� Python ������ģ�����ء�ϵͳ���ݺͿͻ��˽��롣

## ����ԭ��

���ǵ�ǰ��Ŀ�Ĺ������衣�亣��ֱ�Ӹ�ģ�͸���һ�Ź̶��ο�ͼ�����ǰѾ���ɸѡ�Ĺ�ͼ��ϵ��ɫ�ʲ�Ρ��������򡢿ռ�����Ͷ����ϵ����Ϊ�ɵ��õ��������䡣ģ�����������ٻ���Щ��ϵ����õ��ǡ�Ӧ���γ��������Ӿ���ϵ���Ľṹ��ָ����������ĳһ�ž���ͼƬ�ĸ���Ŀ�ꡣ

������ҳ������������Ӿ�����ʱ��ģ�Ϳ��԰�����Ǿ���ͼ��ο���Ϊʩ����׼�����ٷ��������Ӿ���������������������;��߿������Ѹ������������ڹ��ܡ����֡������ʹ���ʵ�֡���ǰ������֤���������ַֹ��л��������Ӿ�һ���ԣ��������Ӿ�����빦��ʵ��֮��ĳ�ͻ�������ȡ���ھ���ģ�͡������������úͲ���ʽ������ϵͳ�Ի�׼֤���������ձ�����Ч����

## ������Χ

- ��ѯ��ɫ�����ʡ������ϵ���ռ䲼�ֺ͹�ͼ����
- �ڴ�������ǰ�ṩ�ɹ�ģ�͵��õ��Ӿ�Լ��
- ��������ȨĿ¼�󣬶����ɽ�����н�ͼ���
- ͨ�� MCP ���� Cursor��Antigravity��DeepSeek Harness��Pi �ȿͻ���

�亣�ṩ�Ӿ�����ʱ��MCP ���ߡ��ͻ��˲����Ԥ�ȹ������Ӿ����á������ֿⲻ����˽��ѵ�����ϡ�

## �Ӿ����õĴ����γ�����

����˵��ֻ�����߲㲽�裬���������Ʒ�߽硣

1. ����ز���Ȩ�����뷶Χ
2. ��ȡ�Ӿ�����
3. ��֯������ϵ��ɵ��ü���
4. ���г�����ѯ�����м��
5. ��װΪ�ɲ�����Ӿ�����

����������ɡ�ѵ���������ڲ�ģ�顢ʵ���¼�Ϳɸ�����������˽���з��С�

<a id="quickstart-zh"></a>

## Դ�벿��

�Ƽ�ʹ�� Python 3.12�����ֲ�ѯ����ʹ�� CPU���״β�ѯ���Ӿ����ú� Python �����⣬���ܻ���Ҫ����Լ 1.5 GB ���ı�����ģ�͡���ͼ�����Ҫ������Ӿ�ģ�͡�

### Windows PowerShell

~~~powershell
git clone https://github.com/santzhm186/visualocean-community.git
Set-Location visualocean-community
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m v6.install_bundle
.\.venv\Scripts\python.exe -m v6.quickstart_probe --character B1_V6.2
~~~

### macOS / Linux

~~~bash
git clone https://github.com/santzhm186/visualocean-community.git
cd visualocean-community
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m v6.install_bundle
python -m v6.quickstart_probe --character B1_V6.2
~~~

B1_V6.2 ��һ��ʾ���Ӿ����� ID�������е� **--character** ����ʷ���ݲ��������ĵ������Ϊ�Ӿ����á�������ѯ�ɹ����ؼ��ɼ�������ͻ��ˣ����������Ҫ�������� MCP��

### �������� MCP ����

�ڿͻ���������ʹ�����⻷����� Python������·���滻Ϊ�����ľ���·����

~~~json
{
  "mcpServers": {
    "visualocean": {
      "command": "/path/to/visualocean-community/.venv/bin/python",
      "args": ["-u", "-m", "v6.visualocean_v6_mcp"],
      "env": {
        "PYTHONPATH": "/path/to/visualocean-community",
        "VISUALOCEAN_ROOT": "/path/to/visualocean-community",
        "PYTHONIOENCODING": "utf-8",
        "VISUALOCEAN_HIDE_APP_TOOLS": "1"
      }
    }
  }
}
~~~

Windows �½� **command** ���� **.venv\Scripts\python.exe** �ľ���·���������������ͻ��ˡ�

<a id="mcp-zh"></a>

## ���ӿͻ���

[Cursor](plugins/cursor-visualocean/) �� [Antigravity](plugins/antigravity-visualocean/) �� [DeepSeek Harness](plugins/dsh-visual-ocean/) �� [Pi](plugins/pi-visualocean/)

<a id="try-a-scene-zh"></a>

## ʹ��ʾ��

> �� Three.js ��һ����ҹ�ֵ����Ȳ�ѯ��ǰ�Ӿ����ã��ٲ�ѯ��ɫ�����պ�·�Ʋ��ʡ���ɺ�˵����Щ����д���˴��롣

����ͻ����ܹ���Ⱦ���������Լ��������ͼ��顣��ֻʹ�þ�����Ȩ��Ŀ¼���������������Ϣ�����ͼ�����߷��ص����ݿ��ܻᷢ�͸���ʹ�õ�ģ�ͷ����̣����[��ȫ����˽](SECURITY.md)��

## �������з���Χ

��ǰ�汾��֤�����Ӿ��������MCP ���úͱ���������·��������֤����ģ�͡���Ŀ���ͺ�ƽ̨���ܻ��ͬ��Ч����Ҳ��������ʦ������Ա����Ŀ���ԡ�

�����汾���ṩѵ��������������������ȡ�ʵ���¼�Ϳɸ��ֽ̡̳��Լ����������Ȥ�������в���Ͳ��ԣ�ʹ������Ҫ���ге�������װ��ģ�����ء���Դ��Ȩ�ͼ������Ų顣

## ����

����Ŀ�����Զ���� [NO Claude, NO Anthropic ����](LICENSE)�������������û��������á��޸ĺͷַ������ַ�ʱ���뱣�����������������[����������](THIRD_PARTY_NOTICES.md) �������á�

�Ӿ�����ѹ�������ܸ������������ļ���ʹ�û��ٷַ�ʱ����ͬʱ�����ֿ����ɡ����ð����ɺ͵��������������

