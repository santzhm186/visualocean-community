# Visual configuration catalog

[English](#english) �� [��������](#��������)

## English

The repository includes several prebuilt visual configurations for exploratory use. Each configuration stores callable visual guidance for a group of scene themes. The host application or game engine still renders the scene.

The labels and file names below are retained for command-line compatibility. Public prose uses **visual configuration** instead of the internal term **character**.

### Source deployment example

Run these commands from the project root after [setting up the dependencies](../README.md#quickstart-zh).

~~~bash
python -m v6.install_bundle --list
python -m v6.install_bundle --character G6
python -m v6.quickstart_probe --character G6_V6.2 --prompt "A courtyard after rain" --entity "roof tiles"
~~~

The identifier passed to **--character** is the visual configuration ID. A successful query confirms that the local runtime can answer a request. It does not measure the quality of a generated scene.

### Available configurations

| ID | Public description | Example scene | Comparison |
|---|---|---|---|
| [B1](B1.md) | Mountain wind and horizon | Open ridges and cloud banks | [G2](G2.md) |
| [B2](B2.md) | Campfire and field equipment | Forest camps and lantern light | [B8](B8.md) |
| [B3](B3.md) | Workshop mechanics | Repair benches and metal parts | [B6](B6.md) |
| [B4](B4.md) | Street movement | Street courts and underpasses | [G8](G8.md) |
| [B5](B5.md) | Historic courtyards | Timber, stone, and museum displays | [G6](G6.md) |
| [B6](B6.md) | Space and industrial structures | Space hardware and hangars | [B3](B3.md) |
| [B7](B7.md) | Mythic landscapes | Ruins and adventure maps | [B5](B5.md) |
| [B8](B8.md) | Night observation | Night skies and observatories | [B2](B2.md) |
| [G1](G1.md) | Greenhouse studies | Greenhouses and botanical details | [G6](G6.md) |
| [G2](G2.md) | Coast roads | Lighthouses and ferry landings | [B1](B1.md) |
| [G3](G3.md) | Market scenes | Stalls and handmade ceramics | [G4](G4.md) |
| [G4](G4.md) | Modern gallery forms | Galleries and folded materials | [G5](G5.md) |
| [G5](G5.md) | Picture-book forms | Paper collage and story scenes | [B7](B7.md) |
| [G6](G6.md) | Rain gardens | Wet roof tiles and garden ponds | [B5](B5.md) |
| [G7](G7.md) | Stage lighting | Curtains and spotlights | [G8](G8.md) |
| [G8](G8.md) | Evening cinema | Neon reflections and evening streets | [B4](B4.md) |

### Additional versions

The repository also contains two maintained variants of the B1 configuration.

| Public description | Package name | Query ID | Intended use |
|---|---|---|---|
| Compact visual configuration | B1_20yr | B1_20yr_V6.2 | Smaller download for palette, material, and placement queries |
| Extended visual configuration | B1_27yr | B1_27yr_V6.4 | Broader scene and object planning checks |

These labels describe released package variants. They do not indicate a general ranking or a proven quality difference.

### Scope and limitations

The configurations are technical-validation artifacts. Their high-level preparation includes authorization review, visual feature extraction, organization of aesthetic relationships, scene-query checks, and runtime packaging. Detailed data composition, training parameters, and experiment records remain private.

Suggestions can vary with the scene, model, host application, and deployment configuration. Review the license in each downloaded archive together with the [repository license](../LICENSE).

## ��������

�ֿ��а���������ڼ�����֤��Ԥ�����Ӿ����á�ÿ������Ϊһ�鳡�������ṩ�ɵ��õ��Ӿ�ָ�������ջ������ɽ����Ӧ�û���Ϸ������ɡ�

Ϊ���������м��ݣ����ֱ�ǩ���ļ����Ա���������������˵��ͳһʹ�á��Ӿ����á�������ʹ���з��׶εġ���ɫ���ƺ���

### Դ�벿��ʾ��

���[������װ](../README.md#quickstart-zh)������Ŀ��Ŀ¼ִ�У�

~~~bash
python -m v6.install_bundle --list
python -m v6.install_bundle --character G6
python -m v6.quickstart_probe --character G6_V6.2 --prompt "A courtyard after rain" --entity "roof tiles"
~~~

**--character** ���ֵ���Ӿ����� ID����ѯ�ɹ�ֻ��˵����������ʱ�ܹ����ؽ�������ܴ������ɻ����������

### ��������

| ID | �������� | ʾ������ | �ɶ��� |
|---|---|---|---|
| [B1](B1.md) | ɽҰ���ƽ�� | ɽ�����Ʋ�Ϳ����� | [G2](G2.md) |
| [B2](B2.md) | Ӫ����Ұ��װ�� | �ּ�Ӫ�غ���� | [B8](B8.md) |
| [B3](B3.md) | ������е | ����̨�����ֺͽ������� | [B6](B6.md) |
| [B4](B4.md) | ��ͷ���� | �򳡡���������¿ռ� | [G8](G8.md) |
| [B5](B5.md) | �Ž�ͥԺ | ľ����ʯ�׺Ͳ������ | [G6](G6.md) |
| [B6](B6.md) | �����빤ҵ�ṹ | �����豸�ͻ��� | [B3](B3.md) |
| [B7](B7.md) | �񻰵�ò | �ż���ð�յ�ͼ | [B5](B5.md) |
| [B8](B8.md) | ҹ��۲� | �ǿպ͹۲�̨ | [B2](B2.md) |
| [G1](G1.md) | ����ֲ�� | ���Һ�ֲ��ϸ�� | [G6](G6.md) |
| [G2](G2.md) | ������· | �����Ͷɴ���ͷ | [B1](B1.md) |
| [G3](G3.md) | �м����� | ̯λ���������� | [G4](G4.md) |
| [G4](G4.md) | �ִ����� | ���Ⱥ��۵����� | [G5](G5.md) |
| [G5](G5.md) | �汾��ʽ | ֽ��ƴ���͹��³��� | [B7](B7.md) |
| [G6](G6.md) | ���԰�� | ���ߺ�ͥԺˮ�� | [B5](B5.md) |
| [G7](G7.md) | ��̨�ƹ� | Ļ���;۹�� | [G8](G8.md) |
| [G8](G8.md) | ĺɫӰԺ | �޺�ͽ־���Ӱ | [B4](B4.md) |

### B1 �����������汾

�ֿ⻹���� B1 �������ѷ������ð汾��

| �������� | ������ | ��ѯ ID | ���÷�Χ |
|---|---|---|---|
| �����Ӿ����� | B1_20yr | B1_20yr_V6.2 | �ʺ��Ȳ�����ɫ�����ʺ�λ�ù�ϵ |
| ��չ�Ӿ����� | B1_27yr | B1_27yr_V6.4 | �ʺϽ��и������ĳ����Ͷ���滮��� |

��Щ����ֻ��ʾ�ѷ����İ��汾������ʾ�ձ�������Ҳ�������Ѿ�֤�������ȶ����������졣

### ��Χ������

��Щ�������ڼ�����֤����߲��γɹ��̰�����Ȩ��顢�Ӿ�������ȡ��������ϵ��֯��������ѯ��������ʱ��װ������������ɡ�ѵ��������ʵ���¼����˽���з��С�

ʵ�ʽ�����ܵ�������ģ�͡�����Ӧ�úͲ�������Ӱ�졣ʹ��ʱ��ͬʱ�鿴���ذ��ڵ������ļ���[�ֿ�����](../LICENSE)��

