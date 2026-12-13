"""Build the VisualOcean V4 episode and acquisition manifests (standard library only)."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


OUTPUT_DIR = Path(__file__).resolve().parent
MEDIA = ('lived_reality', 'print_art_magazine', 'film_tv', 'game_virtual', 'literary_imagined')
TIERS = ('first_person_world', 'world_within_world')
LENS_VALUES = {
    'social': ('balanced', 'solo', 'group'),
    'time_of_day': ('balanced', 'day', 'night', 'dusk_dawn'),
    'framing': ('standard', 'wide', 'closeup'),
    'neatness': ('balanced', 'minimal_neat', 'lively_dense'),
}
ROLES = ('cold_physics', 'common_daily', 'gender_consensus', 'interest_tilt', 'cross_encounter')

# Inclusive month bounds, in parent-before-child order.
LAYERS = (
    (1, 36, {'ROOT_COLD': None}),
    (37, 87, {'M_TRUNK': 'ROOT_COLD', 'F_TRUNK': 'ROOT_COLD'}),
    (88, 96, {'M_OUT': 'M_TRUNK', 'M_IN': 'M_TRUNK', 'F_REAL': 'F_TRUNK', 'F_DREAM': 'F_TRUNK'}),
    (97, 108, {
        'M1_OUTDOOR': 'M_OUT', 'M2_URBAN_ENG': 'M_OUT',
        'M3_QUIET_GAZE': 'M_IN', 'M4_GRAND_FANTASY': 'M_IN',
        'F1_BRIGHT_NATURE': 'F_REAL', 'F2_URBAN_DESIGN': 'F_REAL',
        'F3_PAPER_CLASSIC': 'F_DREAM', 'F4_STAGE_CINEMA': 'F_DREAM',
    }),
    (109, 120, {
        'B1': 'M1_OUTDOOR', 'B2': 'M1_OUTDOOR', 'B3': 'M2_URBAN_ENG', 'B4': 'M2_URBAN_ENG',
        'B5': 'M3_QUIET_GAZE', 'B6': 'M4_GRAND_FANTASY', 'B7': 'M4_GRAND_FANTASY', 'B8': 'M3_QUIET_GAZE',
        'G1': 'F1_BRIGHT_NATURE', 'G2': 'F1_BRIGHT_NATURE', 'G3': 'F2_URBAN_DESIGN', 'G4': 'F2_URBAN_DESIGN',
        'G5': 'F3_PAPER_CLASSIC', 'G6': 'F3_PAPER_CLASSIC', 'G7': 'F4_STAGE_CINEMA', 'G8': 'F4_STAGE_CINEMA',
    }),
)
PARENTS = {branch: parent for _, _, layer in LAYERS for branch, parent in layer.items()}


def ancestry(leaf):
    path = []
    while leaf is not None:
        path.append(leaf)
        leaf = PARENTS[leaf]
    return tuple(reversed(path))


PATHS = {leaf: ancestry(leaf) for leaf in LAYERS[-1][2]}
DESCENDANTS = {branch: [leaf for leaf, path in PATHS.items() if branch in path] for branch in PARENTS}
ACTIVE = {month: tuple(layer) for start, end, layer in LAYERS for month in range(start, end + 1)}

EARLY_OFFSETS = (-27, -22, -17, -12, -7, -2, 2, 7, 12, 17, 22, 27)
MONTHLY_COUNTS = (
    (88, 89, 90, 91, 92, 93, 96, 100, 105, 111, 119, 126)
    + tuple(mean + offset for mean in (160, 220, 280, 340, 400) for offset in EARLY_OFFSETS)
    + (427, 429, 431, 433, 436, 440, 445, 451, 459, 469, 481, 499)
    + (500,) * 12
    + (512, 523, 532, 540, 546, 552, 557, 560, 564, 568, 571, 575)
    + tuple(600 + offset for offset in (-23, -19, -15, -11, -7, -3, 3, 7, 11, 15, 19, 23))
)


def phase(month):
    for end, name in ((36, 'cold_pool_L3'), (60, 'island_build_nodream'), (84, 'light_dream'),
                      (87, 'full_dream_trunk'), (120, 'full_dream_fork')):
        if month <= end:
            return name
    raise ValueError(f'Invalid global month {month}')


def stage_month(month):
    stage, within_stage = divmod(month - 1, 12)
    return stage + 1, within_stage + 1


@dataclass(frozen=True)
class Scene:
    summary: str
    prompt: str
    anchors_zh: tuple[str, ...]
    anchors_en: tuple[str, ...]


def scenes(block):
    """Read one bilingual scene per line, with paired object anchors."""
    result = []
    for line in block.strip().splitlines():
        summary, prompt, anchors = line.strip().split('|')
        zh, en = zip(*(pair.split('=') for pair in anchors.split(';')), strict=True)
        result.append(Scene(summary, prompt, zh, en))
    return tuple(result)


COLD = scenes('''
清晨窗光越过白墙和木地板|Morning window light crossing a white wall and wood floor|窗户=window;白墙=wall;地板=floor
正午窗框投影与桌上的红苹果和黄香蕉|Midday window-frame shadows beside a red apple and a yellow banana on a table|窗框=window frame;苹果=apple;香蕉=banana
傍晚移动的窗光照在蓝碗和绿叶上|Late afternoon window light on a blue bowl and green leaves|窗户=window;碗=bowl;叶子=leaf
自然窗光中的白牛奶、苹果与碗|Milk, an apple and a bowl under changing daylight beside a window|牛奶=milk;苹果=apple;碗=bowl
桌面上的球、方木块、圆盘与圆柱杯|A ball, a cube, a round plate and a cylindrical cup on a table|球=ball;木块=wood block;盘子=plate;杯子=cup
原木纹与棉布的近处纹理|Wood grain and woven cotton on a household table|木板=wood plank;棉布=cotton cloth;桌子=table
清水和水滴沿釉面陶瓷杯滑落|Clear water and droplets on the glazed surface of a ceramic cup|水滴=water drop;陶瓷杯=ceramic cup;碟子=saucer
哑光石头和不锈钢勺在窗光下反射|A matte stone and a stainless steel spoon reflecting window light|石头=stone;钢勺=spoon;窗户=window
前排杯子部分遮住后排的碗和水果|A cup partially blocking a bowl and fruit behind it on a table|杯子=cup;碗=bowl;水果=fruit
餐桌旁前后排列的椅子与盘碗|Chairs overlapping in depth around a dining table with plates and bowls|椅子=chair;餐桌=dining table;盘子=plate
窗边床铺的被子和一前一后的枕头|Overlapping pillows and a blanket on a bed by a window|床=bed;枕头=pillow;被子=blanket
自然光下家人在家中微笑与整理餐桌|A smiling family member setting a table in a room lit by a window|人=person;餐桌=dining table;窗户=window
清水从壶嘴向下落入玻璃杯|Water pouring down from a pitcher into a drinking glass|水壶=pitcher;水=water;玻璃杯=drinking glass
方木积木稳稳叠在桌上与地面上|Wooden blocks stacked on a tabletop and on a floor|积木=toy block;桌子=table;地面=floor
平放的书、垂挂的衣服和承托它们的桌面衣架|Books resting on a table and clothes hanging vertically from hangers|书=book;桌子=table;衣架=clothes hanger
桌椅腿与贴合地面的接触阴影|Contact shadows where table and chair legs meet the floor|桌子=table;椅子=chair;影子=shadow
从楼道进入客厅与阳台的居家动线|A hallway leading to a living room and a balcony with a sofa|楼道=hallway;沙发=couch;阳台=balcony
厨房的切开蔬果和盛着热饭汤的碗|Cut vegetables and fruit, rice and a bowl of soup on a kitchen counter|蔬菜=vegetable;水果=fruit;汤碗=bowl
浴室水盆与阳台边家养猫狗|A bathroom basin and pet cats and dogs near a home balcony|水盆=sink;猫=cat;狗=dog
室内鱼缸里的金鱼与小区栏杆上的麻雀|Goldfish in a home aquarium and sparrows on railings outside|鱼缸=aquarium;金鱼=goldfish;麻雀=sparrow
窗外晴空白云和阴天下的同一片屋顶|Roofs under blue sky and overcast clouds seen through a home window|窗户=window;云=cloud;屋顶=roof
雨水打湿窗玻璃与窗外路面|Rain droplets on window glass above a wet street|雨滴=raindrop;窗户=window;路面=road
透过窗户看雪落在树枝和屋檐上|Snow on branches and eaves seen through a window|窗户=window;树枝=branch;积雪=snow
隔窗观察黄昏橙光和夜间路灯|An orange dusk sky and street lights after dark seen through a window|窗户=window;天空=sky;路灯=street light
春天小区绿地的石板路和发芽树枝|A stone path past grass and budding branches in spring|石板路=path;草地=grass;树枝=branch
春日野花旁的秋千和滑梯|Wildflowers beside swings and a slide in spring|野花=wildflower;秋千=swing;滑梯=playground slide
春日池塘上的鸭子与公园岸边|Ducks on a spring pond near a park bank|鸭子=duck;池塘=pond;草地=grass
夏天树荫与斑马线旁的公交汽车和自行车|Buses, cars and bicycles beside a shaded crosswalk in summer|公交车=bus;汽车=car;自行车=bicycle
夏日水果摊与超市货架|Fruit crates at a stall and groceries on supermarket shelves in summer|水果=fruit;箱子=crate;货架=shelf
夏天晴空积云与入夜后点亮的路灯|Cumulus clouds above a street in summer and lamps along the same street after dark|积云=cumulus cloud;路灯=street light;街道=street
秋天落叶大道和远处的稻田|A leaf-covered avenue with rice fields in the distance in autumn|落叶=fallen leaf;树=tree;稻田=rice field
秋日小河石桥和远处的工地|A stone bridge over a stream with construction equipment in the distance in autumn|小河=stream;石桥=stone bridge;起重机=crane
秋路上正常比例的人体走跑与骑行|People walking, running and cycling along an autumn path|行人=pedestrian;跑步者=runner;自行车=bicycle
冬日枯枝、结霜屋顶与雪地|Bare branches, frosted roofs and snow in winter|枯枝=bare branch;屋顶=roof;雪=snow
冬日行人呼出的白气与结霜窗沿|Visible breath from pedestrians beside a frosted windowsill|行人=pedestrian;窗沿=windowsill;霜=frost
冬夜一家人在亮灯厨房与餐桌边团聚|Family members gathered by a kitchen table with the lights on in winter|家人=person;餐桌=dining table;灯=lamp
''')

KINDERGARTEN = scenes('''
幼儿园教室桌椅、午睡小床和排队洗手|Preschool desks, nap cots and children queuing to wash their hands|课桌=desk;小床=cot;洗手池=sink
操场早操与剪纸泥塑手工桌|Children exercising in a playground and cutting paper or shaping clay at a table|操场=playground;剪刀=scissors;黏土=clay
睡前共读图画书、童话故事和电视动画|A picture book beside a bed and an animated woodland animal on a television|绘本=picture book;床=bed;电视=television
''')
KINDERGARTEN_OUTINGS = scenes('''
春节庙会灯笼与老家村屋|New Year lanterns at a fair and houses in a family village|灯笼=lantern;摊位=market stall;村屋=house
冬末水族馆观察鱼和水母|Fish and jellyfish behind aquarium glass in late winter|鱼=fish;水母=jellyfish;水族箱=aquarium
春游动物园看长颈鹿和斑马|Giraffes and zebras behind fences at a spring zoo visit|长颈鹿=giraffe;斑马=zebra;围栏=fence
春日植物园小路和温室花盆|Paths and plant pots in a botanical garden greenhouse in spring|温室=greenhouse;花盆=flowerpot;小路=path
周末菜市场挑选蔬菜和豆荚|Vegetable crates and pea pods at a weekend market|蔬菜=vegetable;木箱=crate;豆荚=pea pod
端午河岸看龙舟与鼓手|Dragon boats and drummers watched from a riverbank|龙舟=dragon boat;鼓=drum;河岸=riverbank
夏日游乐场里的旋转木马和滑梯|A carousel and a slide at an amusement park in summer|旋转木马=carousel;滑梯=playground slide;遮阳棚=canopy
夏末回老家走过村巷与水井|A village lane and a well on a late-summer family visit|水井=well;村屋=house;石板路=path
中秋月夜家人分月饼|Family members sharing mooncakes under a full moon|月饼=mooncake;月亮=moon;盘子=plate
秋天带落叶回教室做贴画|Children making a collage with autumn leaves in a classroom|落叶=fallen leaf;卡纸=card stock;胶棒=glue stick
冬初公园步道与穿外套的游客|Visitors in coats on a park path in early winter|外套=coat;长椅=bench;步道=path
冬日家人围桌吃饭整理图画书|Family members at a winter meal with picture books beside the table|餐桌=dining table;汤碗=bowl;绘本=picture book
''')
TRUNK_CONSENSUS = {
    'M_TRUNK': scenes('''
积木搭建与小汽车挖掘机模型|Children joining blocks beside toy cars and an excavator model|积木=toy block;小汽车=toy car;挖掘机=excavator
公园踢球踩泥坑和翻恐龙工程车绘本|Children kicking a ball by puddles and turning pages of a book on dinosaurs and trucks|足球=soccer ball;水坑=puddle;绘本=picture book
球场接力与木质航模机械拼装|Schoolchildren running relays and assembling a wooden aircraft model|跑道=running track;接力棒=baton;飞机模型=model airplane
恐龙和太空图鉴、探险动画与积木搭建游戏|Dinosaur skeletons, spacecraft and block structures in books, animation or a construction game|恐龙骨架=dinosaur skeleton;航天器=spacecraft;积木=toy block
'''),
    'F_TRUNK': scenes('''
过家家餐具布偶与采花编草环|Toy plates, stuffed dolls and a ring woven from grass and flowers|餐具=tableware;布偶=stuffed toy;草环=grass wreath
折纸贴画与花店面包房里的童话小动物读物|Folded paper, flowers and loaves near a book about small animals and cottages|折纸=origami;鲜花=flower;面包=bread;绘本=picture book
植物贴画、水彩本和手工课|Children making leaf collages and painting in watercolor notebooks in class|叶子=leaf;画笔=paintbrush;画本=sketchbook
自然纪录片、童话动画和生活模拟游戏里的植物与小屋|Plants and cottages in nature documentaries, animated stories and life simulation games|植物=plant;小屋=cottage;花盆=flowerpot
'''),
}
SCHOOL = scenes('''
教室黑板、粉笔和铅笔盒作业本|A chalkboard, chalk, pencil cases and notebooks on classroom desks|黑板=blackboard;粉笔=chalk;铅笔盒=pencil case;作业本=notebook
数学课用七巧板、钟表与尺规|Tangram pieces, clocks, rulers and compasses in a mathematics lesson|七巧板=tangram;钟=clock;尺子=ruler;圆规=compass
语文看图写话与儿童成语故事|Children writing from picture cards and reading short stories in class|图卡=picture card;书=book;铅笔=pencil
美术课用水彩蜡笔画图并查图鉴|Children using watercolors and crayons beside a picture reference book|水彩颜料=watercolor paint;蜡笔=crayon;图鉴=illustrated guide
音乐教室里听钢琴和看乐谱|A piano, sheet music and children in a music room|钢琴=piano;乐谱=sheet music;琴凳=piano bench
体育课跑道、接力棒和跳绳|Children with relay batons and jump ropes on a school track|跑道=running track;接力棒=baton;跳绳=jump rope
儿童科普百科、自然博物绘本和连环画|Illustrated science books, natural history picture books and comics on a school desk|科普书=science book;绘本=picture book;连环画=comic book
自然纪录片、家庭动画与温和探索积木游戏|Wildlife in a documentary, children in an animated scene and structures in a block game|野生动物=wildlife;儿童=child;积木=toy block
''')
TRUNK_EVENTS = dict(zip((64, 68, 71, 77, 79, 82, 85, 86, 87), scenes('''
春游首次参观自然博物馆的恐龙骨架、矿石和动物展柜|Children visiting a natural history museum with a dinosaur skeleton, mineral samples and animal dioramas|恐龙骨架=dinosaur skeleton;矿石=mineral;展柜=display case
暑假第一次坐长途火车看平原、隧道、山岭与晚霞|Flat fields, tunnels and mountain ridges at sunset seen through a long-distance train window|火车=train;车窗=train window;隧道=tunnel;山岭=mountain
第一次随家人看大海或攀上高山|A family looking out over the sea from a shore or over valleys from a mountain summit|海岸=coast;山峰=mountain;家人=person
学校参观科技馆和天文馆的齿轮墙、棱镜与星空球幕|Schoolchildren viewing gears, a prism and a planetarium dome on a museum visit|齿轮=gear;棱镜=prism;球幕=planetarium dome
盛夏停电夜全家坐竹椅点蜡烛吃西瓜看星星与萤火虫|A family with bamboo chairs, candles and watermelon watching stars and fireflies during a summer power outage|竹椅=chair;蜡烛=candle;西瓜=watermelon;萤火虫=firefly;星星=star
老城早市看手艺人做木工、面点与糖人|Woodworking, dough shaping and sugar figures at an old-town morning market|木工台=workbench;面团=dough;糖人=sugar figurine
盛夏家庭远行看海岸、山谷、古城和夜市|A family visiting a coastline, a valley, old-town lanes and a night market|海岸=coast;山谷=valley;街巷=street;摊位=market stall
夏末雷雨天在家看科普历史绘本与科幻电影、玩建造探索游戏|Rain on a home window beside science and history books, illustrated stories and scenes from films and building games|雨窗=window;科普书=science book;绘本=picture book;屏幕=screen
三年级开学典礼和天文、航模、园艺、美术、戏剧、田径、古建摄影、手工烘焙社团摊位|Third-grade opening assembly and school club tables with telescopes, model aircraft, seedlings, art supplies, costumes, track equipment, building photos and baked goods|望远镜=telescope;飞机模型=model airplane;幼苗=seedling;戏服=costume;跑鞋=running shoe;照片=photograph;面包=bread
'''), strict=True))
TRUNK_EVENT_IDS = {
    64: 'natural_history_museum', 68: 'first_long_distance_train', 71: 'first_sea_or_mountain',
    77: 'science_center_planetarium', 79: 'power_outage_starlight', 82: 'old_town_morning_market',
    85: 'late_summer_family_trip', 86: 'thunderstorm_media_day', 87: 'third_grade_club_fair',
}

FORK_RECURRING = scenes('''
三年级教室的阅读、书包和课间桌游|School bags, reading books and a board game on third-grade classroom desks|书包=backpack;书=book;桌游=board game
三年级科学课的水杯、石头与记录本|Cups of water, rocks and notebooks in a third-grade science lesson|水杯=cup;石头=rock;记录本=notebook
三年级社团活动的图纸、卡纸与小组桌|Diagrams and card stock on shared tables at third-grade club meetings|图纸=diagram;卡纸=card stock;桌子=table
四年级自然课记录植物和天气|Plants, a thermometer and a notebook in a fourth-grade science lesson|植物=plant;温度计=thermometer;本子=notebook
四年级图书角阅读旅行和自然故事|Travel and nature books on the shelves and tables of a fourth-grade reading corner|书=book;书架=bookshelf;桌子=table
四年级同伴在学校活动室画图搭模型|Fourth-grade classmates drawing diagrams and assembling models at school activity tables|铅笔=pencil;图纸=diagram;模型=model
五年级跨学科小组用地图、量具和记录纸|Fifth-grade groups working with maps, measuring tools and notes|地图=map;卷尺=tape measure;记录纸=paper
五年级学校图书角的公路、动物与工具读物|Books about roads, animals and tools in a fifth-grade reading corner|书=book;书架=bookshelf;桌子=table
五年级下课后的校舍、书包和家庭作业桌|School corridors, backpacks and homework tables after fifth-grade classes|走廊=hallway;书包=backpack;书桌=desk
''')
FORK_SEASONAL = scenes('''
新学期整理课本和寒天校园外套|Textbooks and winter coats on a school day at the start of term|课本=textbook;外套=coat;书包=backpack
开春校园小树旁的同伴游戏|Classmates playing beside budding trees in a schoolyard|树=tree;球=ball;操场=playground
春季校园观察花草并在纸上记录|Schoolchildren observing spring plants and writing notes on paper|花=flower;叶子=leaf;笔记本=notebook
春季课间操与学校跑道|Children exercising together on the school track in spring|跑道=running track;跑鞋=running shoe;同学=child
初夏学校劳动课与菜园浇水|Schoolchildren watering a vegetable garden at the start of summer|浇水壶=watering can;菜苗=seedling;园艺手套=gardening glove
夏日课后打球和放在场边的水瓶|Children playing ball with water bottles beside a court in summer|球=ball;水瓶=water bottle;球场=court
暑期和家人买菜做午饭|A family buying vegetables and preparing lunch during summer break|蔬菜=vegetable;菜篮=basket;炖锅=pot
暑假图书馆借阅和归还读物|Children borrowing and returning books at a library in summer|书=book;书架=bookshelf;柜台=counter
秋季开学的校门与新课本|A school entrance and new textbooks at the start of autumn term|校门=gate;课本=textbook;书包=backpack
秋日校外小径散步捡落叶|Children collecting fallen leaves on a path outside school in autumn|落叶=fallen leaf;步道=path;树=tree
冬前同伴在教室用尺子和铅笔|Classmates using rulers and pencils inside a classroom in late autumn|尺子=ruler;铅笔=pencil;课桌=desk
冬日放学与家中围桌晚饭|Children leaving school in winter and sitting with family for dinner|外套=coat;餐桌=dining table;碗=bowl
''')


@dataclass(frozen=True)
class Story:
    lived_percent: int
    # Relative media weights in canonical order after lived_reality.
    media_weights: tuple[int, int, int, int]
    lens_tags: tuple[str, str, str, str]
    core: tuple[Scene, ...]
    encounters: dict[int, tuple[str, Scene]]
    origin: Scene | None = None


def story(lived, media, lens, core, encounters, origin=None):
    entries = {}
    for line in encounters.strip().splitlines():
        month, event, scene = line.strip().split(' ', 2)
        entries[int(month)] = (event, scenes(scene)[0])
    return Story(lived, media, tuple(lens.split()), scenes(core), entries,
                 scenes(origin)[0] if origin else None)


FORK_STORIES = {
    'M_OUT': story(75, (5, 2, 2, 1), 'group day wide lively_dense', '''
三年级户外社团爬山野炊与扎营|Third-grade club members hiking and cooking beside tents on a hillside|帐篷=tent;山坡=hillside;炊具=cooking pot
周末在小区修理铺拆装旧零件|Hands taking apart old components on a neighborhood repair bench|工作台=workbench;扳手=wrench;齿轮=gear
街头球场与铁路天桥上的奔跑观察|Children running by a street court and a railway footbridge|球场=court;铁路=railway track;天桥=footbridge
雨后马路看车轮、积水和交通灯|Vehicle wheels, puddles and traffic lights on a street after rain|汽车=car;水坑=puddle;交通灯=traffic light
''', '''
7 winter_space_fantasy_films 寒假在家看太空和奇幻动画电影|Spacecraft and a castle in animated films watched during winter break|航天器=spacecraft;城堡=castle;行星=planet
8 historic_buildings_museum 随学校参观古建筑博物馆|Schoolchildren visiting wooden halls and stone stairs at a historic architecture museum|木梁=wood beam;石阶=stone step;展柜=display case
'''),
    'M_IN': story(60, (4, 2, 2, 2), 'solo night standard minimal_neat', '''
新房间的书桌书架与天文科幻神话读物|A desk and shelves with astronomy, science fiction and mythology books in a new bedroom|书桌=desk;书架=bookshelf;书=book
历史博物馆里的器物与陈列柜|Artifacts and display cases at a history museum|展柜=display case;陶罐=pottery jar;青铜器=bronze vessel
台灯下翻漫画和看天文纪录片|Comics beside a desk lamp and a telescope in an astronomy documentary|漫画=comic book;台灯=desk lamp;望远镜=telescope
探索三维世界里的遗迹和山谷|Ruins and valleys in a 3D exploration game|遗迹=ruins;山谷=valley;拱门=arch
''', '''
9 class_picnic_kites 春游与全班在郊野公园野餐放风筝|A class picnic with kites in a country park in spring|风筝=kite;野餐垫=picnic blanket;草地=grass
11 relatives_barbecue 暑假在亲戚家和家人户外烧烤|A family grilling outdoors at a relative's home during summer break|烤架=grill;餐桌=table;烤串=skewer
'''),
    'F_REAL': story(75, (6, 2, 1, 1), 'solo day closeup minimal_neat', '''
给阳台花草浇水并观察叶片|Potted flowers and leaves being watered on a balcony|花盆=flowerpot;叶子=leaf;浇水壶=watering can
和家长逛早市再回家做点心|Produce at a morning market and pastries being prepared at home|菜篮=basket;面团=dough;烤盘=baking tray
与家人坐轮渡和汽车看沿途风景|A family looking out from a ferry and a car on a road trip|轮渡=ferry;车窗=car window;海岸=coast
参观现代美术馆并观察街角的玻璃和墙面|Glass panels and wall surfaces at a modern gallery and on a street corner|玻璃=glass;墙面=wall;展柜=display case
''', '''
6 rainy_fantasy_and_picture_books 雨天周末在沙发边看奇幻动画和童话绘本|Forest characters in an animated film and a picture book by a couch on a rainy day|绘本=picture book;沙发=couch;电视=television
10 old_cinema_film 在老影院看一场旧电影|A film projected inside an old cinema with rows of seats|银幕=projection screen;电影座椅=theater seat;投影机=projector
'''),
    'F_DREAM': story(60, (4, 3, 2, 1), 'solo dusk_dawn standard minimal_neat', '''
社区绘本馆的纸本故事和木书架|Illustrated stories and wooden shelves in a community children's library|绘本=picture book;书架=bookshelf;长椅=bench
雨天园林青瓦、水池与演奏民乐的亭子|Tiled roofs, a pond and a pavilion with folk instruments in a garden in the rain|青瓦=roof tile;水池=pond;古筝=guzheng
儿童舞台剧灯束和老影院投影|Stage lights in a children's play and a projector inside an old cinema|舞台=stage;追光灯=spotlight;放映机=projector
三维奇幻游戏里的水下拱门和云中小路|Underwater arches and paths in clouds in a 3D fantasy game|拱门=arch;云=cloud;小路=path
''', '''
4 seaside_botanical_sketching 秋游到海边植物园采风写生|Children sketching leaves in a seaside botanical garden in autumn|素描本=sketchbook;叶子=leaf;海岸=coast
9 kitchen_and_morning_market 和家人整理厨房并逛热闹早市|Family members tidying kitchen utensils and shopping for vegetables at a crowded morning market|厨具=kitchen utensil;蔬菜=vegetable;摊位=market stall
'''),
    'M1_OUTDOOR': story(75, (5, 3, 1, 1), 'group day wide balanced', '''
春天地理兴趣组踏青辨认云和地貌|A geography group identifying clouds and landforms on a spring walk|积云=cumulus cloud;山丘=hill;地图=map
夏天在森林搭帐篷生火和观察昆虫|Tents, a campfire and insects at a forest campsite in summer|帐篷=tent;篝火=campfire;昆虫=insect
秋攀山脊远望云海与变色层林|A ridge overlooking clouds and layers of autumn trees|山脊=ridge;云层=cloud;树林=forest
冬季雪原冰溪与野外生存图鉴|A snowfield, an icy stream and an illustrated guide to winter field skills|雪原=snowfield;冰溪=stream;图鉴=illustrated guide
''', '''
4 industrial_exhibition 参观现代工业展馆里的机器与流水线|Machinery and a production line at a modern industrial exhibition|机器=machine;传送带=conveyor belt;展板=display panel
7 busy_night_market 逛繁华夜市的小吃摊和人群|Food stalls and crowds at a busy night market|摊位=market stall;灯笼=lantern;行人=pedestrian
11 science_fiction_space_film 看一场科幻太空片里的飞船和行星|A spacecraft and planets in a science fiction film|飞船=spacecraft;行星=planet;银幕=projection screen
'''),
    'M2_URBAN_ENG': story(75, (4, 2, 3, 1), 'group day standard minimal_neat', '''
春天在车库拆修旧自行车和钟表|A bicycle and a clock being repaired in a garage in spring|自行车=bicycle;钟表=clock;扳手=wrench
夏天穿过街头球场、滑板公园和高架桥下|A street court and a skatepark beneath an overpass in summer|球场=court;滑板=skateboard;高架桥=overpass
秋天参观铁路编组站和跨江大桥|A railway yard and a bridge over a river visited in autumn|铁路=railway track;机车=locomotive;桥=bridge
冬天拼机械模型并沿雨雪街头跑步|An assembled mechanical model and runners on a street with sleet in winter|机械模型=mechanical model;跑鞋=running shoe;雪=snow
''', '''
2 fantasy_comics 在家翻读有森林和城堡的奇幻漫画|Forest paths and a castle on the pages of a fantasy comic|漫画=comic book;森林=forest;城堡=castle
7 three_days_wooded_coast 暑假在海边山林住三天|A house among coastal hills and trees during a three-day summer stay|海岸=coast;山林=forest;屋子=house
10 quiet_old_town 逛安静的古镇石巷|Stone paved alleys and tiled buildings in a quiet old town|石巷=alley;瓦片=roof tile;木门=wooden door
'''),
    'M3_QUIET_GAZE': story(65, (4, 2, 2, 2), 'solo night standard minimal_neat', '''
春天在省博物馆和古建老街写生|Sketchbooks, historic buildings and exhibits on a spring museum outing|素描本=sketchbook;木梁=wood beam;展柜=display case
夏夜在阁楼和天台认星座看月食|A telescope for viewing constellations and a lunar eclipse on an attic roof in summer|望远镜=telescope;星座=constellation;月亮=moon
秋雨中走过老寺庙和石桥并翻推理漫画|A temple and a stone bridge in autumn rain, with a detective comic|寺庙=temple;石桥=stone bridge;漫画=comic book
冬夜台灯下整理旧物图录并看黑白电影|An antiques catalog under a desk lamp and stills from black-and-white films in winter|图录=catalog;台灯=desk lamp;银幕=projection screen
''', '''
4 school_sports_day 和同学参加热闹校园运动会|Classmates running and cheering at a school sports day|跑道=running track;接力棒=baton;观众=spectator
7 sunny_grass_camping 在晴天开阔草地扎营|Tents and picnic gear on an open grassy field on a sunny day|帐篷=tent;草地=grass;野餐垫=picnic blanket
10 temple_fair_morning_market 逛庙会早市看摊位和蒸食|Food steam and stalls at a temple fair morning market|摊位=market stall;蒸笼=steamer basket;灯笼=lantern
'''),
    'M4_GRAND_FANTASY': story(50, (3, 3, 3, 1), 'solo dusk_dawn wide minimal_neat', '''
春天看火箭纪录片和手绘幻想王国地图|A rocket in a documentary and a hand-drawn map of an imaginary kingdom|火箭=rocket;地图=map;铅笔=pencil
夏天游玩三维科幻建造与奇幻角色扮演游戏|Space structures and a forest settlement in 3D construction and fantasy role-playing games|空间站=space station;森林=forest;屋子=house
秋天逛航空航天馆与奇幻画展|Aircraft displays and paintings of imaginary lands at autumn exhibitions|飞机=airplane;展柜=display case;画框=picture frame
冬天看太空电影与奇幻冒险动画|Spacecraft and distant mountain villages in space films and fantasy animation in winter|航天器=spacecraft;山峦=mountain;村屋=house
''', '''
3 groceries_and_family_cooking 帮家人逛菜市场买菜做饭|Vegetable shopping at a market and food preparation with family|蔬菜=vegetable;菜篮=basket;锅=pot
6 quiet_greenhouse 逛安静的植物温室|Plant pots and seedlings inside a quiet greenhouse|温室=greenhouse;花盆=flowerpot;幼苗=seedling
10 rural_fruit_picking 秋游在普通乡村农田摘果子|Children picking fruit in rural fields on an autumn outing|果树=fruit tree;果篮=basket;田地=field
'''),
    'F1_BRIGHT_NATURE': story(75, (6, 2, 1, 1), 'solo day closeup balanced', '''
春天玻璃花房栽盆花和压干花标本|Rows of pots in a glass greenhouse and flowers pressed on paper in spring|花盆=flowerpot;花瓣=petal;温室=greenhouse
夏天沿海公路旅行拍海岛灯塔|An island lighthouse photographed on a summer coastal road trip|海岸=coast;灯塔=lighthouse;公路=road
秋天收集落叶、贝壳和晴雨海岸明信片|Autumn leaves, shells and postcards showing a coast in sun and rain|落叶=fallen leaf;贝壳=seashell;明信片=postcard
冬天向阳窗台水培与翻阅海洋博物志|Water-grown plants on a sunny winter windowsill beside a marine field guide|水培瓶=glass jar;植物=plant;图鉴=illustrated guide
''', '''
3 neon_mall 晚上逛亮着霓虹灯的都市商场|Neon lights and shoppers inside an urban mall at night|霓虹灯=neon light;商场=shopping mall;行人=pedestrian
7 childrens_stage_play 看儿童舞台剧|Children's theater performers on a stage with curtains|舞台=stage;幕布=curtain;演员=performer
11 old_city_architecture 参观老城古建筑群|Tiled roofs and timber halls in an old-city architectural complex|屋顶=roof;木梁=wood beam;石阶=stone step
'''),
    'F2_URBAN_DESIGN': story(70, (5, 2, 2, 1), 'group day closeup minimal_neat', '''
春天烘焙发酵和折纸几何多面体|Rising dough and folded paper polyhedra in spring|面团=dough;烤盘=baking tray;折纸=origami
夏天逛创意市集、陶艺坊和美术馆建筑展|Market stalls, pottery workshops and an architectural exhibition in summer|摊位=market stall;陶轮=pottery wheel;建筑模型=architectural model
秋天观察玻璃幕墙、织布染色与橱窗|Glass facades, dyed textiles and shop windows observed in autumn|玻璃幕墙=glass facade;布料=fabric;橱窗=display window
冬天做节日点心与翻设计画册|Holiday pastries in a winter kitchen and pages from a design catalog|烤盘=baking tray;点心=pastry;画册=catalog
''', '''
4 school_forest_hike_picnic 跟学校去森林徒步野餐|Schoolchildren hiking and picnicking in a forest|小径=trail;背包=backpack;野餐垫=picnic blanket
8 planetarium_dome 去天文馆看星空球幕|A star field projected onto a planetarium dome|球幕=planetarium dome;星星=star;放映机=projector
11 rainy_watercolor_story 下雨时翻读水彩童话书|A watercolor storybook beside a rain-covered window|绘本=picture book;雨窗=window;书页=page
'''),
    'F3_PAPER_CLASSIC': story(55, (5, 2, 1, 2), 'solo dusk_dawn closeup minimal_neat', '''
春天在旧书店绘本角用树叶和水彩拼贴小书|Pressed leaves and watercolor collages in a booklet at a secondhand bookshop in spring|树叶=leaf;绘本=picture book;水彩颜料=watercolor paint
夏季雨中的古镇园林、青瓦和荷塘|Tiled garden roofs and a lotus pond in an old town during summer rain|青瓦=roof tile;荷花=lotus;池塘=pond
秋天练竹笛琴弦毛笔字与读四季童话|A bamboo flute, strings and a brush beside seasonal storybooks in autumn|竹笛=bamboo flute;毛笔=calligraphy brush;绘本=picture book
冬季书房墨砚、手工绘本和窗外雾山|An inkstone and handmade book by a study window facing misty mountains in winter|墨砚=inkstone;绘本=picture book;山=mountain
''', '''
5 modern_subway_gallery 逛现代地铁车站和美术馆|Modern subway platforms and contemporary gallery spaces|地铁站=subway station;列车=train;展厅=gallery
8 crowded_food_street 去热闹美食街看小吃摊|Steaming food stalls on a crowded food street|摊位=market stall;蒸笼=steamer basket;行人=pedestrian
10 school_observatory 秋夜随学校去天文台架望远镜看星星|Schoolchildren setting up a telescope at an observatory under the stars on an autumn night|望远镜=telescope;三脚架=tripod;星星=star;天文台=observatory
'''),
    'F4_STAGE_CINEMA': story(50, (3, 4, 2, 1), 'solo night wide minimal_neat', '''
春天看奇幻舞台剧和幕后灯光|A fantasy stage play and lighting equipment backstage in spring|舞台=stage;幕布=curtain;追光灯=spotlight
夏天用胶片相机研究棱镜并玩奇幻三维游戏|A film camera and prism beside scenes from a 3D fantasy game in summer|胶片相机=film camera;棱镜=prism;拱门=arch
秋日黄昏去老影院看电影剧照|Film stills inside an old cinema at dusk in autumn|剧照=film still;售票窗=ticket window;银幕=projection screen
冬日雨夜窗外霓虹倒影和星海剧场动画|Neon reflected in a rain-streaked window and an animated star field on a winter night|霓虹灯=neon light;雨窗=window;星星=star
''', '''
4 sunny_greenhouse_zoo 晴天去玻璃花房和动物园|A sunlit greenhouse with plants and a zoo enclosure on a clear day|温室=greenhouse;花盆=flowerpot;动物=animal
8 morning_market_kitchen 逛嘈杂早市并到厨房做饭|Crowded morning market stalls and a kitchen with pots on a stove|摊位=market stall;锅=pot;炉灶=stove
10 daytime_school_sports_day 白天参加学校操场运动会|Children competing on a school track in daylight|跑道=running track;接力棒=baton;运动鞋=sneaker
'''),
}

FORK_STORIES.update({
    'B1': story(75, (6, 2, 1, 1), 'group day wide balanced', '''
气象站辨认积雨云卷云与风向标百叶箱|Cumulonimbus and cirrus clouds above a weather vane and instrument shelter|卷云=cirrus cloud;风向标=weather vane;百叶箱=instrument shelter
四季山脊远眺草甸、海崖、秋林与雪峰|Ridges overlooking spring meadows, summer sea cliffs, autumn forests and snowy winter peaks|草甸=meadow;海崖=sea cliff;雪峰=mountain
对照等高线地图、航空照片和地貌图鉴里的河湾滩涂与岩层|River bends, tidal flats and rock layers in contour maps, aerial photographs and geography books|等高线地图=contour map;河湾=river bend;滩涂=tidal flat
晴天和伙伴骑车穿过开阔田野|Friends on bicycles crossing open fields in daylight|自行车=bicycle;田野=field;同伴=person
''', '''
4 rain_night_noodle_shop 雨夜在老街小面馆躲雨吃饭|Noodle bowls and a rain-covered window inside an old street noodle shop at night|面碗=bowl;雨窗=window;筷子=chopsticks
8 paper_lantern_craft 学校手工课制作纸灯笼|Hands folding paper into a lantern in a crafts class|纸灯笼=paper lantern;卡纸=paper;剪刀=scissors
11 science_fiction_building_game 假期玩科幻太空建造游戏|Space modules under construction in a science fiction building game|空间站=space station;飞船=spacecraft;舱体=module
''', '和同伴登顶看日出和云海|Hikers on a mountain summit watching sunrise above low clouds|山峰=mountain;云层=cloud;背包=backpack'),
    'B2': story(75, (5, 2, 1, 2), 'group night closeup lively_dense', '''
夏秋森林扎营劈柴生火，挂营灯、烧水烤串和看萤火虫|Campers setting up tents and splitting wood beside a campfire, lantern, kettle, grill and bench under stars with fireflies|帐篷=tent;篝火=campfire;露营灯=camping lantern;水壶=kettle;烤架=grill;木长椅=bench;萤火虫=firefly
林间溪流追踪松鼠、溪蟹、啄木鸟与倒木边脚印|Squirrels, stream crabs, woodpeckers and tracks beside a moss-covered fallen log|松鼠=squirrel;溪蟹=crab;啄木鸟=woodpecker;脚印=footprint;倒木=fallen log
第一人称查看绳结、指南针、望远镜和户外工具|Hands tying knots beside a compass, binoculars, folding knife and backpack|绳子=rope;指南针=compass;双筒望远镜=binoculars;折叠刀=pocketknife;背包=backpack
伙伴围着营火交谈并整理露营装备|Friends talking around a campfire and sorting camping gear at night|篝火=campfire;帐篷=tent;长椅=bench
''', '''
3 modern_architecture_gallery 跟家人去城市美术馆看现代建筑展|A family viewing architectural models in a city gallery|建筑模型=architectural model;展柜=display case;家人=person
7 library_research_day 周末在安静图书馆查一整天资料|A reader consulting reference books at a library desk|书=book;书桌=desk;书架=bookshelf
11 neon_amusement_park 逛繁华霓虹游乐场|An illuminated carousel and crowds in an amusement park at night|旋转木马=carousel;霓虹灯=neon light;人群=crowd
''', '钻进森林搭庇护所并沿地上脚印追踪动物|A shelter frame and animal tracks among trees at a forest camp|绳子=rope;树枝=branch;脚印=footprint'),
    'B3': story(70, (4, 2, 4, 0), 'solo day closeup minimal_neat', '''
车库工作台排列扳手、螺丝刀、黄铜齿轮、电路和木工刨子|A workbench with wrenches, screwdrivers, brass gears, circuits and a hand plane|扳手=wrench;螺丝刀=screwdriver;齿轮=gear;电路板=circuit board;刨子=hand plane
平视观察钢桁架桥、机车转向架、港口吊机和水闸|Eye-level views of truss bridges, locomotive bogies, harbor cranes and sluice gates|桥=bridge;机车=locomotive;吊机=crane;水闸=sluice gate
航模和物理课的滑轮杠杆、串联电路和木质飞机骨架|Pulleys, levers, a series circuit and a wooden plane frame in a physics lesson|滑轮=pulley;杠杆=lever;电路板=circuit board;木质飞机=model airplane
工程大百科剖视图与工业纪录片里的机器内部|Cutaway diagrams and documentary views of the inside of machines|剖视图=cutaway diagram;齿轮=gear;电机=motor
''', '''
3 orchard_picnic 春天在开花的果园野餐看落花|A picnic under flowering orchard trees in spring with petals on the ground|花瓣=petal;野餐垫=picnic blanket;果树=fruit tree
6 family_fairy_tale_animation 和家人看一场童话动画电影|A cottage and forest animals in an animated fairy-tale film watched with family|小屋=cottage;松鼠=squirrel;银幕=projection screen
8 seaside_sunset 去海边踩水看夕阳|Feet in shallow seawater with the sun setting over the horizon|海水=seawater;海滩=beach;太阳=sun
''', '动手修好旧机械闹钟和收音机|Hands repairing gears in a mechanical alarm clock beside a radio|闹钟=alarm clock;收音机=radio;齿轮=gear'),
    'B4': story(75, (4, 4, 1, 1), 'group day wide lively_dense', '''
晴日和黄昏的街头球场、滑板坡道和队友起跳|Teammates jumping on street courts and skate ramps beside a hoop and painted wall|滑板=skateboard;篮球=basketball;篮筐=basketball hoop;坡道=ramp
立交斑马线、地铁进站和雨后积水车灯倒影|Traffic on an overpass, pedestrians at a crosswalk and headlights reflected in puddles by a subway entrance|斑马线=crosswalk;天桥=overpass;地铁=train;积水=puddle
夜市沸腾面摊、自行车和巷口便利店|Steaming noodle stalls, bicycles and a corner shop at a night market|面摊=food stall;自行车=bicycle;店铺=shop
运动动画和街拍纪实画册中的跑跳动作|Running and jumping in sports animation and street photography books|运动员=athlete;球场=court;摄影集=photo book
''', '''
4 temple_rain 独自在安静古寺听一下午雨声|Rain falling from temple eaves into an empty courtyard in the afternoon|寺庙=temple;屋檐=eaves;雨滴=raindrop
7 botanical_butterfly_specimens 去植物园近距离观察蝴蝶标本|Close views of butterfly specimens at a botanical garden|蝴蝶=butterfly;标本盒=display case;放大镜=magnifying glass
10 balcony_moon 深夜在阳台静看月亮|The moon beyond a balcony railing at night|月亮=moon;阳台=balcony;栏杆=railing
''', '拿到第一块滑板并加入校篮球队|A first skateboard beside school teammates and a basketball hoop|滑板=skateboard;篮球=basketball;篮筐=basketball hoop'),
    'B5': story(65, (5, 2, 3, 0), 'solo day standard minimal_neat', '''
古建斗拱飞檐、铜门环、石阶、长廊古塔和石拱桥|Timber bracket sets, tiled eaves, bronze door rings, stone steps, pagodas and arch bridges|斗拱=timber bracket;门环=door knocker;石阶=stone step;石拱桥=arch bridge
博物馆里的青铜器、陶瓷残片、木雕花窗与旧石碑|Bronze vessels, ceramic shards, carved windows and inscribed stone at a museum|青铜器=bronze vessel;陶片=ceramic shard;木窗=wooden window;石碑=stone stele
阴雨和薄雾中青石板与滴水屋檐|Wet stone paving and water dripping from tiled eaves in a misty old lane|石板=flagstone;屋檐=eaves;雨滴=raindrop
传统营造图录、考古纪录片与古建三维场景|Historic construction drawings, archaeological documentaries and 3D views of timber buildings|建筑图=architectural drawing;木梁=wood beam;石柱=stone column
''', '''
4 friends_sunny_football 跟朋友在阳光球场踢球|Friends playing football on a field in the sun|足球=soccer ball;球门=goal;草坪=lawn
7 science_museum_space_capsule 参观现代科技馆航天舱|A space capsule and its display platform in a modern science museum|航天舱=space capsule;展台=display platform;舱门=hatch
11 modern_dessert_market 在现代甜品集市逛摊位|Desserts in colored trays at a modern market|糕点=pastry;托盘=tray;摊位=market stall
''', '与祖父走访木构古刹和石拱桥并拍摄|A child and grandfather photographing wooden temples and stone arch bridges|相机=camera;古刹=temple;石拱桥=arch bridge'),
    'B6': story(45, (3, 3, 5, 1), 'solo night wide minimal_neat', '''
仰看火箭发射架，观察射电阵列、风电塔、芯片和数据机柜|Low-angle views of launch towers, radio telescopes and wind turbines, with data racks and chips in laboratories|发射架=launch tower;射电望远镜=radio telescope;风力机=wind turbine;芯片=chip
太空电影与机甲图册里的空间站对接和异星基地|Docking spacecraft and a planetary base in space films and robot concept drawings|空间站=space station;宇宙飞船=spacecraft;机器人=robot
三维太空建造游戏地图中的轨道船坞、工业行星和全息仪表|Orbital shipyards, industrial terrain and in-world holographic instruments in a 3D space construction game|船坞=shipyard;行星=planet;仪表=instrument panel
计算机逻辑和航天画册里的电路板、航天服与星际旅行|Circuit boards, astronaut suits and interstellar travel diagrams in books|电路板=circuit board;航天服=spacesuit;图册=illustrated guide
''', '''
4 old_town_market 逛温暖杂乱的老城菜市场|Crowded produce stands in an old-town market|蔬菜=vegetable;篮子=basket;摊位=market stall
7 southern_old_town_bamboo 暑假住一周南方古镇和竹林|A traditional southern town and bamboo grove during a summer stay|竹子=bamboo;木屋=house;石路=path
10 creek_roasted_sweet_potatoes 在森林溪边生火烤红薯|Sweet potatoes roasting over a fire beside a forest stream|红薯=sweet potato;篝火=campfire;小溪=stream
''', '在航天馆仰望运载火箭喷口并试用编程积木|A child beneath a rocket nozzle and trying programmable blocks in a space museum|火箭喷口=rocket nozzle;积木=toy block;展台=display platform'),
    'B7': story(45, (4, 3, 3, 2), 'group dusk_dawn wide lively_dense', '''
实地看雾中雪峰、石堡遗址、夕阳峡谷与雷雨前红杉林|Misty snowy peaks, stone fortress ruins, a canyon at sunset and redwoods before a storm|雪峰=mountain;石堡=fortress;峡谷=canyon;红杉=redwood
冒险电影与动画里的火把古厅、帆船破浪和林间遗迹|Torch-lit halls, sailing ships and forest ruins in adventure films and animation|火把=torch;帆船=sailing ship;遗迹=ruins
三维奇幻游戏里穿过城镇广场、森林营地和高原遗迹|Town squares, forest camps and plateau ruins in a 3D fantasy game|广场=square;帐篷=tent;遗迹=ruins
手绘幻想大陆地图与神话读物里的龙和骑士|Hand-drawn maps of an imaginary continent beside books about dragons and knights|地图=map;龙=dragon;骑士=knight;书=book
''', '''
3 modern_science_lab 安静坐在现代科技馆看物理实验|A seated visitor watching a physics experiment in a modern science center|棱镜=prism;试验台=lab bench;椅子=chair
7 quiet_supermarket_stationery 在整洁的超市买文具|Pencils and notebooks on shelves in a quiet supermarket|铅笔=pencil;笔记本=notebook;货架=shelf
11 repair_shop_bicycle 平视观察修理铺的自行车结构|An eye-level view of a bicycle frame and gears in a repair shop|自行车=bicycle;齿轮=gear;工作台=workbench
''', '读完世界神话与奇幻长篇后画自己的大陆地图|A child drawing a continent map beside volumes of mythology and fantasy|地图=map;铅笔=pencil;书=book'),
    'B8': story(60, (4, 2, 1, 3), 'solo night wide minimal_neat', '''
阁楼窗边的望远镜剪影、星图、月坑和银河|A telescope at an attic window with star charts, lunar craters and the Milky Way|望远镜=telescope;星图=star chart;月坑=lunar crater;银河=Milky Way
无人雨夜的单盏路灯、湿路和空站台|A single streetlight, wet pavement and an empty bus stop on a rainy night|路灯=street light;路面=road;站台=bus stop
推理与数学桌面上的棋盘、放大镜、钟和编码笔记|A chessboard, magnifying glass, clock and coded notes on a desk|棋盘=chessboard;放大镜=magnifying glass;时钟=clock;笔记本=notebook
深空摄影图册、推理漫画和黑白悬疑电影里的线索|Deep-space photo books, detective comics and black-and-white mystery scenes with clues|星云=nebula;漫画=comic book;台灯=desk lamp
''', '''
3 sunny_class_kites 大晴天和全班春游放风筝|A class flying kites together in spring sunshine|风筝=kite;草地=grass;同学=child
7 bakery_help 在温暖的面包房帮忙做面包|Hands helping shape dough at a bakery|面团=dough;烤盘=baking tray;面包=bread
11 rural_animals_documentary 看晴日乡村动物纪录片|Farm animals and green fields in a countryside wildlife documentary in daylight|牛=cow;羊=sheep;田野=field
''', '生日收到入门望远镜后在书桌旁调试|A child adjusting a first telescope beside a desk after receiving it as a birthday present|望远镜=telescope;三脚架=tripod;书桌=desk'),
})

FORK_STORIES.update({
    'G1': story(75, (6, 3, 0, 1), 'solo day closeup minimal_neat', '''
玻璃温室和四季花圃的透光花瓣、多肉叶和喷雾|Backlit petals, succulent leaves and water mist in a glass greenhouse and garden beds|温室=greenhouse;花瓣=petal;多肉植物=succulent;喷壶=spray bottle
微距观察露珠、蝴蝶翅鳞、苔藓孢子与瓢虫授粉|Close views of dew, butterfly wing scales, moss spores and insects on flowers|露珠=dew drop;蝴蝶=butterfly;苔藓=moss;瓢虫=ladybug
纸夹干花标本、植物插图和显微镜玻片图谱|Pressed flowers in paper, botanical diagrams and microscope slides|干花=dried flower;显微镜=microscope;玻片=microscope slide
午后庭院里窗光照着叶片与花盆|Afternoon sunlight on leaves and plant pots in a courtyard|花盆=flowerpot;叶子=leaf;庭院=courtyard
''', '''
3 evening_musical 晚上去剧院看舞台音乐剧|Performers and spotlights on a theater stage during an evening musical|演员=performer;舞台=stage;追光灯=spotlight
7 rainy_night_subway 坐地铁穿过雨夜霓虹商务区|A subway train passing neon lights and wet glass in a business district at night|地铁=train;霓虹灯=neon light;玻璃幕墙=glass facade
11 mechanical_rail_exhibition 参观机械铁道展|Gears and locomotives at a railway exhibition|齿轮=gear;机车=locomotive;铁轨=railway track
''', '救活一棵枯萎的植物并透过放大镜观察露珠下的叶脉|A child studying the veins of a revived plant through a magnifying glass and dew drops|叶子=leaf;放大镜=magnifying glass;露珠=dew drop'),
    'G2': story(75, (6, 3, 1, 0), 'solo day wide balanced', '''
海岸灯塔、礁石浪花、轮渡甲板和远处货轮|A lighthouse, waves breaking on rocks, a ferry deck and a distant cargo ship|灯塔=lighthouse;礁石=coastal rock;轮渡=ferry;货轮=cargo ship
公路车窗外的电线杆、田野、黄昏服务区与小站月台|Utility poles and fields from a car window, a rest stop at dusk and a small station platform|车窗=car window;电线杆=utility pole;田野=field;站台=platform
渔村晒网、彩色木船、潮汐滩涂与贝壳珊瑚|Fishing nets drying by wooden boats, tidal flats, shells and coral near a fishing village|渔网=fishing net;木船=wooden boat;贝壳=seashell;珊瑚=coral
旅行明信片与海洋公路纪录片上的岬角和海面|Headlands and the sea on travel postcards and in coastal road documentaries|明信片=postcard;岬角=headland;公路=road
''', '''
3 attic_fairy_tale_book 在阁楼书房读完厚童话书|A thick fairy tale book open under a lamp in an attic study|书=book;台灯=desk lamp;书桌=desk
7 cookies_busy_kitchen 周末在热闹厨房学烤曲奇|People making cookies together on baking trays in a busy kitchen|曲奇=cookie;烤盘=baking tray;烤箱=oven
11 starry_puzzle_game 玩星空解谜游戏|A star field and geometric puzzle pieces in an exploration game|星星=star;几何拼块=puzzle piece;拱门=arch
''', '和家人沿海自驾并用旧相机拍照|A child using an old camera during a family drive along the coast|相机=camera;汽车=car;海岸=coast'),
    'G3': story(75, (5, 4, 0, 1), 'group day closeup lively_dense', '''
厨房里面粉、发酵面团、焦糖、蒸汽和果酱瓶|Flour, rising dough, caramel, steam and jam jars on a kitchen counter|面粉=flour;面团=dough;果酱瓶=jam jar;炖锅=pot;面包=bread
早市花鸟摊、染织布料与节庆灯会|Produce and bird stalls, dyed textiles and festival lanterns|蔬果=produce;竹篮=basket;布料=fabric;灯笼=lantern
手作工坊的陶轮、毛线、扣子与木雕勺|A pottery wheel, yarn, sewing buttons and carved wooden spoons in a workshop|陶轮=pottery wheel;毛线=yarn;纽扣=button;木勺=wooden spoon
美食纪录片与手绘食谱上的烤盘、炖锅与成品|Baking trays, cooking pots and plated food in food documentaries and illustrated recipes|烤盘=baking tray;炖锅=pot;食谱=cookbook
''', '''
4 white_gallery_geometry 去白色现代美术馆参观几何展|Geometric sculptures in a white modern gallery|展厅=gallery;雕塑=sculpture;几何体=polyhedron
8 solitary_midnight_stars 深夜独自抬头看星空|A single person looking at the stars at night|行人=person;星星=star;夜空=night sky
11 mountaintop_cloud_sea 去山顶吹风看开阔云海|An open view of clouds below a mountain summit|山峰=mountain;云层=cloud;岩石=rock
''', '看酵母把面团发起并观察旧货集市手艺人的工具|A child seeing yeast dough rise and watching artisans use tools at a secondhand market|面团=dough;工作台=workbench;摊位=market stall'),
    'G4': story(65, (4, 1, 5, 0), 'solo day standard minimal_neat', '''
现代建筑的清水混凝土、玻璃倒影、弧形楼梯与日光投影|Exposed concrete, facade reflections, a curved staircase and sunlight casting geometric shadows|混凝土=concrete;玻璃幕墙=glass facade;楼梯=staircase;影子=shadow
白色展厅、街角门面和整齐陈列的咖啡器皿|White gallery rooms, storefronts and arranged cups in a cafe|展厅=gallery;门面=storefront;杯子=cup
折纸多面体、对称镶嵌、透视网格与色卡|Folded paper polyhedra, symmetrical tiles, perspective grids and color cards|折纸=origami;多面体=polyhedron;色卡=color swatch
建筑平面设计画册、纪录片与三维几何解谜空间|Design books, architectural documentaries and 3D puzzle spaces with geometric stairs|建筑摄影集=photo book;楼梯=staircase;拱门=arch;几何体=polyhedron
''', '''
5 muddy_forest_skewers 和同伴在泥泞森林里野营烤串|Friends grilling skewers beside tents in a muddy forest campground|帐篷=tent;烤串=skewer;泥地=mud
8 crowded_night_market_snacks 在人挤人的老城夜市吃摊位小吃|Crowds eating food at old-town night-market stalls|摊位=market stall;小吃=food;行人=pedestrian
11 vintage_fairy_tale_picture_book 翻看旧童话绘本|Pages of an older fairy tale picture book with animals and a cottage|绘本=picture book;小屋=cottage;兔子=rabbit
''', '在数学课做对称多面体，并到现代建筑展看比例模型|Symmetrical polyhedra in class and scale models in an architecture exhibition|多面体=polyhedron;尺子=ruler;建筑模型=architectural model'),
    'G5': story(50, (5, 2, 0, 3), 'solo day closeup balanced', '''
纸本绘本里的水彩晕染、彩铅与拼贴森林动物小屋|Watercolor washes, colored pencil marks and collage shapes showing forest animals by a cottage|绘本=picture book;彩铅=colored pencil;小屋=cottage;松鼠=squirrel
窗台小猫、木书桌、林间蘑菇松果和秋千布偶|A cat on a windowsill, a wooden desk, mushrooms and pine cones, and a cloth doll on a swing|猫=cat;书桌=desk;蘑菇=mushroom;松果=pine cone;秋千=swing;布偶=cloth doll
手绘动画和寓言童话中的动物与林间木屋|Animals and a woodland cabin in hand-drawn animation and fairy tales|动物=animal;木屋=cabin;森林=forest;书页=page
四季中的晨雾草地、橘粉晚霞和雪天亮灯木屋|Mist over grass at dawn, an orange-pink sunset and a lit cabin window in snow|草地=grass;晚霞=sunset;木屋=cabin;积雪=snow
''', '''
4 high_speed_train_metropolis 坐高铁穿过现代钢筋混凝土大都市|Concrete towers and rail viaducts seen through a high-speed train window|高铁=high-speed train;车窗=train window;高楼=tower
8 mechanical_bridge_exhibition 参观机械桥梁工程展|Bridge truss models, gears and load diagrams at an engineering exhibition|桥梁模型=bridge model;齿轮=gear;展柜=display case
10 school_observatory 秋夜随学校去天文台看星星与大望远镜|Schoolchildren viewing stars with a large telescope at an observatory on an autumn night|望远镜=telescope;星星=star;天文台=observatory;穹顶=dome
''', '用树叶、水彩和卡纸亲手装订第一本绘本|Hands binding a first picture book with leaves, watercolors and card stock|树叶=leaf;水彩颜料=watercolor paint;卡纸=card stock;绘本=picture book'),
    'G6': story(60, (5, 1, 1, 3), 'solo dusk_dawn standard minimal_neat', '''
雨雾园林青瓦飞檐、花窗月门后的池塘与小桥乌篷|Gray tiles, a lattice window and moon gate framing a pond, stone bridge and covered boat in rain|青瓦=roof tile;花窗=lattice window;月亮门=moon gate;锦鲤=koi;乌篷船=covered boat
书房的宣纸砚台、毛笔、青瓷热茶、折扇与古琴|Paper, inkstone, brush, steaming celadon tea cup, folding fan and guqin in a study|砚台=inkstone;毛笔=calligraphy brush;茶杯=teacup;折扇=folding fan;古琴=guqin
晨雾溪谷、寒梅、秋水芦苇与远山|Morning mist over a valley, plum branches, reeds and mountains beyond autumn water|溪谷=valley;梅枝=plum branch;芦苇=reed;山=mountain
古诗词、传统山水花鸟图录和水墨动画及三维园林|Mountains, birds and garden ponds in poetry, illustrated catalogs, ink animation and 3D scenes|山=mountain;鸟=bird;池塘=pond;画册=art catalog
''', '''
4 sunny_street_sports_match 大晴天去热闹街头运动场看比赛|A crowd watching a sports match on a street court in bright daylight|球场=court;球=ball;观众=spectator
7 metal_led_technology_expo 逛有金属装置和LED灯的科技展|Metal devices and LED lights inside a technology exhibition|仪器=instrument;LED灯=LED light;展台=display platform
11 outdoor_barbecue 和同伴户外吃烧烤|People sharing grilled food around an outdoor grill|烤架=grill;烤串=skewer;桌子=table
''', '春雨午后听着古筝独自走过园林月亮门|A child walking through a garden moon gate beside a pavilion with a guzheng during spring rain|月亮门=moon gate;古筝=guzheng;雨滴=raindrop'),
    'G7': story(45, (3, 4, 4, 1), 'group night wide lively_dense', '''
剧场幕布追光穿烟、夜间旋转木马、水母馆与流星|Spotlight beams through stage haze, a carousel at night, illuminated jellyfish and meteors|幕布=curtain;追光灯=spotlight;旋转木马=carousel;水母=jellyfish;流星=meteor
奇幻动画与歌舞影片里的星海飞船、云城与舞会|Spacecraft, castles in clouds and dancers in animated fantasy and musical films|飞船=spacecraft;城堡=castle;舞者=dancer
三维探索游戏的发光海底遗迹与云海滑翔|Glowing underwater ruins and gliders above clouds in 3D exploration games|遗迹=ruins;滑翔翼=glider;云层=cloud
舞台设计稿和交响童话剧本里的戏服与道具|Costume and prop drawings beside a fairy tale stage script and a score|戏服=costume;道具=stage prop;剧本=script;乐谱=sheet music
''', '''
4 morning_produce_market 上午和家人去农贸市场买菜|A family buying vegetables from stalls at a morning produce market|蔬菜=vegetable;菜篮=basket;摊位=market stall
7 ordinary_school_calisthenics 晴日校园操场做课间操|Children doing calisthenics on a school playground in daylight|操场=playground;同学=child;跑道=running track
11 repair_wrench 仔细观察修车扳手的结构|A wrench and its jaws on a bicycle repair bench|扳手=wrench;工作台=workbench;自行车=bicycle
''', '坐剧院第一排看交响童话剧，见追光将舞台变成星空和海底|Front-row view of an orchestral fairy tale play as spotlights shift from stars to underwater shapes|舞台=stage;追光灯=spotlight;乐谱=sheet music;幕布=curtain'),
    'G8': story(55, (4, 4, 0, 2), 'solo night wide minimal_neat', '''
黄昏雨夜车窗、咖啡馆玻璃和湿路上的霓虹与路灯|Rain-covered car and cafe windows, neon reflected in wet asphalt and an empty bus stop at dusk|车窗=car window;雨滴=raindrop;霓虹灯=neon light;路灯=street light;公交站=bus stop
老影院放映机、暗房胶片、电影票根与三棱镜分光|Projector beams through dust, film in a darkroom, ticket stubs and a prism splitting light|放映机=projector;胶片=photographic film;票根=ticket stub;棱镜=prism
剧情电影静帧里的长椅、空站台和人物背影|An empty platform, a bench and a figure seen from behind in drama film stills|站台=platform;长椅=bench;人物=person
胶片摄影集和观察日常的散文中的雨窗与街角|Rain-streaked windows and street corners in film photography collections and descriptive prose|摄影集=photo book;雨窗=window;街角=street corner
''', '''
4 midday_class_picnic 正午和全班在开阔草地野餐|Classmates sharing a picnic on an open lawn in midday sun|草地=grass;野餐垫=picnic blanket;同学=child
8 crowded_bakery_market 逛热闹的烘焙早市|Crowds and trays of bread at a busy morning baking market|面包=bread;托盘=tray;摊位=market stall
11 sunny_glass_greenhouse 去阳光下的玻璃花房观察花朵|Flowers in pots beside sunlit glass in a greenhouse|温室=greenhouse;花盆=flowerpot;花朵=flower
''', '在老影院看胶片电影，带着旧相机研究雨窗折射|An old film camera by a rain-covered window after a screening in an old cinema|胶片相机=film camera;雨滴=raindrop;窗玻璃=window'),
})


REAL = (100, 0, 0, 0, 0)
BALANCED_LENS = tuple(values[0] for values in LENS_VALUES.values())
BASE_EXCLUSIONS = ('水印广告', 'AI 畸变', '恐怖血腥')
COLD_EXCLUSIONS = ('插画和动画', '游戏画面', '合成或滤镜摆拍', '物理或透视畸变')
POOL_FIELDS = (
    'asset_pool_id', 'shared_branches', 'stage', 'month_in_stage', 'global_month',
    'stage_month', 'dev_phase', 'target_count', 'role_bucket', 'reality_frame_mix',
    'medium_counts', 'reality_tier_counts', 'temperament_lens_quota',
    'core_scene_summary', 'clip_prompt_en', 'expected_object_anchors',
    'expected_object_anchors_en', 'hard_exclude', 'milestone_event',
)

# Curated cross-encounters default to lived scenes. These events also depict the
# contents of books, films or games, alongside the experience of viewing them.
ENCOUNTER_MEDIA = {
    'winter_space_fantasy_films': (20, 0, 80, 0, 0),
    'rainy_fantasy_and_picture_books': (20, 30, 40, 0, 10),
    'old_cinema_film': (25, 0, 75, 0, 0),
    'science_fiction_space_film': (20, 0, 80, 0, 0),
    'fantasy_comics': (20, 70, 0, 0, 10),
    'rainy_watercolor_story': (20, 55, 0, 0, 25),
    'science_fiction_building_game': (20, 0, 0, 80, 0),
    'family_fairy_tale_animation': (20, 0, 80, 0, 0),
    'rural_animals_documentary': (20, 0, 80, 0, 0),
    'attic_fairy_tale_book': (20, 50, 0, 0, 30),
    'starry_puzzle_game': (20, 0, 0, 80, 0),
    'vintage_fairy_tale_picture_book': (20, 60, 0, 0, 20),
}


@dataclass(frozen=True)
class EpisodePlan:
    scene: Scene
    count: int
    role: str
    media: tuple[int, ...] = REAL
    lens: tuple[str, ...] = BALANCED_LENS
    milestone: str | None = None


def apportion(total, weights):
    """Allocate whole items by largest remainder, breaking ties by input order."""
    denominator = sum(weights)
    splits = [divmod(total * weight, denominator) for weight in weights]
    counts = [whole for whole, _ in splits]
    order = sorted(range(len(weights)), key=lambda index: -splits[index][1])
    for index in order[:total - sum(counts)]:
        counts[index] += 1
    return counts


def quota_for_month(prior, total, percent):
    """Carry rounding forward within a split so its volume closes exactly."""
    return ((prior + total) * percent + 50) // 100 - (prior * percent + 50) // 100


def cold_plan(month, total):
    scene = COLD[month - 1]
    observations = (
        ('场景整体', 'documentary view showing how the objects sit in the scene'),
        ('物体细节', 'clear shapes and surface details of the objects in the scene'),
        ('空间与光线', 'natural spatial relationships, shadows and light in the scene'),
    )
    return [
        EpisodePlan(
            Scene(f'{scene.summary}：{label}', f'{scene.prompt}, {focus}',
                  scene.anchors_zh, scene.anchors_en),
            count, 'cold_physics',
        )
        for (label, focus), count in zip(observations, apportion(total, (1, 1, 1)), strict=True)
    ]


def trunk_plan(month, within, branch, total, prior):
    daily_count = quota_for_month(prior, total, 75)
    counts = apportion(daily_count, (1, 1, 1))
    milestone = TRUNK_EVENT_IDS.get(month)
    if month <= 60:
        school, outing, media_scene = (
            KINDERGARTEN[(month - 37) % 2], KINDERGARTEN_OUTINGS[within - 1], KINDERGARTEN[2],
        )
        outing_media, media_mix = REAL, (60, 20, 12, 0, 8)
        consensus_scene = TRUNK_CONSENSUS[branch][(month - 37) % 2]
        consensus_mix = (92, 5, 1, 0, 2)
    else:
        school = SCHOOL[(month - 61) % 6]
        outing = TRUNK_EVENTS.get(month, SCHOOL[(month - 58) % 6])
        media_scene = SCHOOL[6 + (month - 61) % 2]
        outing_media = (25, 25, 25, 15, 10) if month == 86 else REAL
        media_mix = (37, 26, 16, 10, 11) if media_scene == SCHOOL[6] else (37, 12, 24, 17, 10)
        consensus_scene = TRUNK_CONSENSUS[branch][2 + (month - 61) % 2]
        consensus_mix = (73, 11, 7, 5, 4)
    return [
        EpisodePlan(school, counts[0], 'common_daily'),
        EpisodePlan(outing, counts[1], 'common_daily', outing_media, milestone=milestone),
        EpisodePlan(media_scene, counts[2], 'common_daily', media_mix),
        EpisodePlan(consensus_scene, total - daily_count, 'gender_consensus', consensus_mix),
    ]


def cross_plan(month, within, branch, count):
    story = FORK_STORIES[branch]
    if within in story.encounters:
        event, scene = story.encounters[within]
        return EpisodePlan(scene, count, 'cross_encounter', ENCOUNTER_MEDIA.get(event, REAL),
                           milestone=event)

    peers = [FORK_STORIES[peer] for peer in ACTIVE[month] if peer != branch]
    differences = [
        sum(own != other for own, other in zip(story.lens_tags, peer.lens_tags, strict=True))
        for peer in peers
    ]
    contrasting = [peer for peer, distance in zip(peers, differences, strict=True)
                   if distance == max(differences)]
    peer = contrasting[(within - 1) % len(contrasting)]
    scene = peer.core[(within - 1) % len(peer.core)]
    lens = tuple(
        neutral if own == other else other
        for neutral, own, other in zip(BALANCED_LENS, story.lens_tags, peer.lens_tags, strict=True)
    )
    return EpisodePlan(scene, count, 'cross_encounter', (55, 14, 11, 10, 10), lens)


def fork_plan(month, stage, within, branch, total, prior):
    daily_count = quota_for_month(prior, total, 40)
    cross_count = quota_for_month(prior, total, 17)
    daily = apportion(daily_count, (1, 1))
    interest = apportion(total - daily_count - cross_count, (1, 1))

    story = FORK_STORIES[branch]
    # Convert the story's relative weights without rounding its lived share.
    media_weight = sum(story.media_weights)
    media = (story.lived_percent * media_weight,) + tuple(
        (100 - story.lived_percent) * weight for weight in story.media_weights
    )
    primary_index = (within - 1) // 3 if stage == 9 else (within - 1) % len(story.core)
    core = story.core[primary_index]
    secondary = story.core[(primary_index + 1) % len(story.core)]
    origin = story.origin is not None and within == 1

    recurring = FORK_RECURRING[(stage - 8) * 3 + (within - 1) % 3]
    season_index = (within + 5) % 12 if stage == 8 else within - 1
    return [
        EpisodePlan(recurring, daily[0], 'common_daily', (55, 20, 9, 8, 8)),
        EpisodePlan(FORK_SEASONAL[season_index], daily[1], 'common_daily', (95, 3, 1, 0, 1)),
        EpisodePlan(story.origin if origin else core, interest[0], 'interest_tilt', media,
                    story.lens_tags, f'{branch.lower()}_origin' if origin else None),
        EpisodePlan(core if origin else secondary, interest[1], 'interest_tilt', media,
                    story.lens_tags),
        cross_plan(month, within, branch, cross_count),
    ]


def episode_record(month, stage, within, branch, slot, plan):
    month_id = f'S{stage:02d}M{within:02d}'
    shared = plan.role == 'common_daily'
    counts = dict(zip(MEDIA, apportion(plan.count, plan.media), strict=True))
    lived = counts[MEDIA[0]]
    primary = [tag for tag, neutral in zip(plan.lens, BALANCED_LENS, strict=True) if tag != neutral]
    return {
        'episode_id': f'{month_id}_{branch}_EP{slot:02d}',
        'asset_pool_id': f'{month_id}_{"COMMON" if shared else branch}_POOL{slot:02d}',
        'shared_branches': list(ACTIVE[month]) if shared else [branch],
        'branch_id': branch,
        'parent_branch_id': PARENTS[branch],
        'stage': stage,
        'month_in_stage': within,
        'global_month': month,
        'stage_month': f'{stage}-{within}',
        'dev_phase': phase(month),
        'target_count': plan.count,
        'role_bucket': plan.role,
        'reality_frame_mix': {medium: count / plan.count for medium, count in counts.items()},
        'medium_counts': counts,
        'reality_tier_counts': dict(zip(TIERS, (lived, plan.count - lived), strict=True)),
        'temperament_lens_quota': {
            'primary_lens': '/'.join(primary) if primary else 'balanced',
            'max_ratio': 0.70,
            'lens_tags': dict(zip(LENS_VALUES, plan.lens, strict=True)),
        },
        'core_scene_summary': plan.scene.summary,
        'clip_prompt_en': plan.scene.prompt,
        'expected_object_anchors': list(plan.scene.anchors_zh),
        'expected_object_anchors_en': list(plan.scene.anchors_en),
        'hard_exclude': list(BASE_EXCLUSIONS + (COLD_EXCLUSIONS if plan.role == 'cold_physics' else ())),
        'milestone_event': plan.milestone,
    }


def build_manifest():
    episodes = []
    pools = {}
    for first, last, layer in LAYERS:
        prior = 0
        for month in range(first, last + 1):
            total = MONTHLY_COUNTS[month - 1]
            stage, within = stage_month(month)
            for branch in layer:
                if month <= 36:
                    plans = cold_plan(month, total)
                elif month <= 87:
                    plans = trunk_plan(month, within, branch, total, prior)
                else:
                    plans = fork_plan(month, stage, within, branch, total, prior)
                for slot, plan in enumerate(plans, 1):
                    episode = episode_record(month, stage, within, branch, slot, plan)
                    episodes.append(episode)
                    pool_record = {key: episode[key] for key in POOL_FIELDS}
                    pool = pools.setdefault(episode['asset_pool_id'], {**pool_record, 'episode_ids': []})
                    if any(pool[key] != value for key, value in pool_record.items()):
                        raise ValueError(f"Conflicting pool definitions for {episode['asset_pool_id']}")
                    pool['episode_ids'].append(episode['episode_id'])
            prior += total
    return episodes, list(pools.values())


def summarize_manifest(episodes, pools):
    branch_months = set()
    branch_counts = Counter()
    character_counts = Counter()
    for episode in episodes:
        branch, count = episode['branch_id'], episode['target_count']
        branch_months.add((branch, episode['global_month']))
        branch_counts[branch] += count
        for leaf in DESCENDANTS[branch]:
            character_counts[leaf] += count

    periods = {}
    for name, (first, last, _) in zip(
        ('cold', 'gender_trunks', 'split_2', 'split_3', 'split_4'), LAYERS, strict=True,
    ):
        period_episodes = [row for row in episodes if first <= row['global_month'] <= last]
        period_pools = [row for row in pools if first <= row['global_month'] <= last]
        role_impressions = Counter()
        role_unique = Counter()
        for row in period_episodes:
            role_impressions[row['role_bucket']] += row['target_count']
        for row in period_pools:
            role_unique[row['role_bucket']] += row['target_count']
        periods[name] = {
            'global_months': [first, last],
            'branch_months': sum(first <= month <= last for _, month in branch_months),
            'impressions': role_impressions.total(),
            'unique_items': role_unique.total(),
            'impressions_by_role': dict(role_impressions),
            'unique_items_by_role': dict(role_unique),
        }

    return {
        'branch_months': len(branch_months),
        'episode_count': len(episodes),
        'unique_pool_count': len(pools),
        'full_tree_impressions': branch_counts.total(),
        'unique_asset_count': sum(pool['target_count'] for pool in pools),
        'unique_medium_counts': {medium: sum(pool['medium_counts'][medium] for pool in pools)
                                 for medium in MEDIA},
        'impressions_by_branch': dict(branch_counts),
        'items_by_character': {leaf: character_counts[leaf] for leaf in PATHS},
        'periods': periods,
    }


def write_json(path, data, *, jsonl=False):
    """Publish a complete UTF-8 file by replacing it after serialization."""
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8', newline='\n',
                                delete=False) as stream:
            temporary = Path(stream.name)
            if jsonl:
                for record in data:
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            else:
                json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write('\n')
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    episodes, pools = build_manifest()
    summary = summarize_manifest(episodes, pools)
    write_json(OUTPUT_DIR / 'episode_manifest.jsonl', episodes, jsonl=True)
    write_json(OUTPUT_DIR / 'unique_pools.jsonl', pools, jsonl=True)
    write_json(OUTPUT_DIR / 'manifest_summary.json', summary)
    print(f"{summary['branch_months']:,} branch-months, {len(episodes):,} episodes, "
          f"{len(pools):,} pools, {summary['unique_asset_count']:,} unique items, "
          f"{summary['full_tree_impressions']:,} impressions")
    print(', '.join(f'{medium}={count:,}' for medium, count in summary['unique_medium_counts'].items()))


if __name__ == '__main__':
    main()
