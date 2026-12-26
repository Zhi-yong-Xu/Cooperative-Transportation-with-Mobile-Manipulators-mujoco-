"""按 YAML type 组装策略，入口不用知道控制器类名。"""


class Registry:
    def __init__(self, name):
        self.name = name
        self._items = {}

    def register(self, key):
        def register_class(cls):
            if key in self._items:
                raise ValueError(f'{self.name}: duplicate {key!r}')
            self._items[key] = cls
            return cls
        return register_class

    @property
    def available(self):
        return tuple(self._items)

    def resolve(self, key):
        if key not in self._items:
            raise ValueError(f'{self.name}: unknown {key!r}, choose {self.available}')
        return self._items[key]

    def create(self, key, *args, **kwargs):
        return self.resolve(key)(*args, **kwargs)


algorithm_registry = Registry('algorithm')
