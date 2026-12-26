"""Read-only full-rate contact audit; does not change model or controller state."""

CATEGORIES = ('self_collision', 'robot_robot', 'payload_bypass', 'unexpected_ground', 'other')


class ContactAudit:
    def __init__(self, model):
        self.body_names = tuple(model.body(int(b)).name for b in model.geom_bodyid)
        self.geom_names = tuple(model.geom(g).name or f'geom#{g}' for g in range(model.ngeom))
        self.nodes = tuple(n.partition('/')[0] if n.startswith('robot') else None
                           for n in self.body_names)
        self.rollers = tuple('_roller_' in n for n in self.body_names)
        self.payload = tuple(int(b) == model.body('grasped_object').id for b in model.geom_bodyid)
        self.ground = model.geom('ground').id
        self.initial = {cat: [] for cat in CATEGORIES}
        self.steps = dict.fromkeys(CATEGORIES, 0)
        self.first = dict.fromkeys(CATEGORIES)

    def classify(self, g0, g1):
        """Only a roller touching the ground is expected during welded transport."""
        if g0 == self.ground or g1 == self.ground:
            other = g1 if g0 == self.ground else g0
            return None if self.rollers[other] else 'unexpected_ground'
        if self.payload[g0] or self.payload[g1]:
            return 'payload_bypass'
        node0, node1 = self.nodes[g0], self.nodes[g1]
        if node0 is not None and node1 is not None:
            return 'self_collision' if node0 == node1 else 'robot_robot'
        return 'other'

    def observe(self, data, time, *, initial=False):
        pairs = {}
        for contact in data.contact:
            if contact.efc_address < 0 and not (initial and contact.dist <= 0.):
                continue
            g0, g1 = map(int, contact.geom)
            if min(g0, g1) < 0:
                continue  # This model has no flex geoms.
            category = self.classify(g0, g1)
            if category is not None:
                pairs.setdefault(category, set()).add(tuple(sorted((g0, g1))))
        for category, ids in pairs.items():
            if not initial:
                self.steps[category] += 1
            if initial or self.first[category] is None:
                records = [{'bodies': [self.body_names[g] for g in pair],
                            'geoms': [self.geom_names[g] for g in pair]} for pair in sorted(ids)]
                if initial:
                    self.initial[category] = records
                else:
                    self.first[category] = {'time_s': time, 'pairs': records}
        return pairs

    def summary(self):
        return {key: {'initial_pairs': self.initial[key], 'steps': self.steps[key],
                      'first_step': self.first[key]} for key in CATEGORIES}
