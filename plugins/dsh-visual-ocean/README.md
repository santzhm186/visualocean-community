# �亣 VisualOcean for DeepSeek Harness

���������ӱ����� VisualOcean MCP ���񣬼��� DeepSeek Harness 0.2.x �� 0.3.x����ǰ�����汾���ڼ�����֤�棬�����Ȱ�[����Ŀ˵��](../../README.md#quickstart-zh)��Դ�벿����ɱ��ز�ѯ��顣

����ű���Ҫ PowerShell 7��npm �� DeepSeek Harness�����ڲֿ��Ŀ¼���У�

~~~powershell
pwsh -File plugins/dsh-visual-ocean/scripts/reinstall-dsh.ps1 -CheckOnly
pwsh -File plugins/dsh-visual-ocean/scripts/reinstall-dsh.ps1
~~~

�ű�Ĭ��ʹ�òֿ�� Python ���⻷����Windows ʹ�� .venv/Scripts/python.exe��macOS �� Linux ʹ�� .venv/bin/python����Ҫָ������������ʱʹ�� -PythonPath��Ҳ����ͨ�� DSH_CLI ָ�� dsh ��ִ���ļ���

��װ��ɺ󣬽ű���Ѳֿ�·�����浽 ~/.visualocean/dsh.json���Զ��� VISUALOCEAN_DATA_DIR ʱ���뱣֤��װ�ű������з���ʹ��ͬһĿ¼���ɰ������е� alpha11Root �� pythonPath ��Ǩ��Ϊ VISUALOCEAN_ROOT �� VISUALOCEAN_PYTHON��

���ֻ�������Ӻ�ת���������ߵ��á����������ģ�ͣ�Ҳ����ŵ���ɽ����DeepSeek Harness �д򿪡��亣�������󣬿���ʹ�� vo_v6_list_characters �鿴�Ѱ�װ���Ӿ����ã�ʹ�� vo_v6_conceive ��ȡ�ṹ���Ӿ�ָ������ģ����Ŀ��Ҫ�����ӿ���Ϣʱ�����Դ� compact=false ��ȡ interface_schema �� scene_params��

����ڿ��ű���������ʹ�� /visual-ocean/mcp ·�ɣ����� SECURITY.md ���ƿɶ�дĿ¼��

