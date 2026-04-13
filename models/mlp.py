import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_channels, output_dim, num_blocks, drop_rate=0) -> None:
        super(MLP, self).__init__()

        self.blocks = nn.ModuleList()
        self.input_block = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels),
        )

        for b in range(num_blocks):
            self.blocks.append(
                nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels//4),
                    nn.BatchNorm1d(hidden_channels//4),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_channels//4, hidden_channels),
                    nn.BatchNorm1d(hidden_channels),
                    nn.ReLU(inplace=True)
                )
            )

        self.output_layer = nn.Linear(hidden_channels, output_dim)
        # self.layers = []
        # c_prev = input_dim
        # for i, c in enumerate(channels):
        #     self.layers += [
        #         nn.Linear(c_prev, c),
        #         nn.BatchNorm1d(c),
        #         nn.ReLU(inplace=True),
        #         nn.Dropout(0.01 if i == 0 else drop_rate)
        #     ]

        #     c_prev = c

        # self.layers += [
        #     nn.Linear(c_prev, output_dim)
        # ]

        # self.layers = nn.Sequential(*self.layers)

    def forward(self, x):
        # out = self.layers(x)

        x = self.input_block(x)
        for b in self.blocks:
            x = x + b(x)
        out = self.output_layer(x)

        return out


class DAE(nn.Module):
    def __init__(self, args) -> None:
        super(DAE, self).__init__()

        self.encoder = MLP(args.input_dim, args.encoder_channels, args.emb_dim, args.encoder_blocks, 0.1)
        self.decoder = MLP(args.emb_dim, args.decoder_channels, args.input_dim, args.decoder_blocks)
        self.classifier = MLP(args.input_dim + args.emb_dim, args.cls_channels, 1, args.cls_blocks, 0.1)

    def add_noise(self, x, noise_factor=0.1):
        return x + torch.randn_like(x) * noise_factor

    def forward(self, x, need_decode=False):
        if need_decode:
            x = self.add_noise(x)
            emb = self.encoder(x)
            rebuild = self.decoder(emb)
            out = self.classifier(torch.cat([x, emb], dim=1))
            return out + 0*rebuild.mean(), rebuild
        else:
            emb = self.encoder(x)
            out = self.classifier(torch.cat([x, emb], dim=1))

            return out
