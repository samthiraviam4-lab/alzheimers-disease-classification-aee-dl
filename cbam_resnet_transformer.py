import torch
import torch.nn as nn
from cbam_resnet import CBAMResNet  # if this is same file, remove this line


class CBAMResNetWithTransformer(nn.Module):
    """
    Hybrid model:
    - Uses CBAMResNet as the CNN backbone
    - Hooks the last Conv2d feature map (B, C, H, W)
    - Flattens spatial dims into tokens and passes through a TransformerEncoder
    - Uses a CLS token for classification
    """
    def __init__(
        self,
        num_classes=4,
        nhead=8,
        num_layers=2,
        dim_feedforward=1024,
        dropout=0.1,
    ):
        super().__init__()

        # 1) Backbone (your original CBAMResNet)
        self.backbone = CBAMResNet(num_classes=num_classes)

        # OPTIONAL: remove final classifier of backbone (we only need features)
        if hasattr(self.backbone, "fc") and isinstance(self.backbone.fc, nn.Linear):
            self.backbone.fc = nn.Identity()

        # 2) Find the last Conv2d layer in the entire backbone
        last_conv = None
        for m in self.backbone.modules():   # <-- FIXED: was self.backbone.base.modules()
            if isinstance(m, nn.Conv2d):
                last_conv = m

        if last_conv is None:
            raise RuntimeError("No Conv2d layer found in CBAMResNet backbone.")

        # Will store the feature map from the hook
        self._feature = None

        def hook_fn(module, input, output):
            # output is expected to be (B, C, H, W)
            self._feature = output

        # Register forward hook on the last conv layer
        last_conv.register_forward_hook(hook_fn)

        # Channel dimension for Transformer (embed dim)
        d_model = last_conv.out_channels
        self.d_model = d_model

        # 3) Ensure nhead divides d_model
        if d_model % nhead != 0:
            for h in [8, 4, 2, 1]:
                if d_model % h == 0:
                    nhead = h
                    break
            else:
                nhead = 1
            print(f"[INFO] Adjusted nhead to {nhead} for d_model={d_model}")

        # 4) Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False,  # we feed (S, B, E)
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # 5) CLS token (learnable)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        # 6) Final classifier
        self.fc = nn.Linear(d_model, num_classes)

        self._init_weights()

    def _init_weights(self):
        # Initialize CLS token + classifier
        if hasattr(nn.init, "trunc_normal_"):
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        else:
            nn.init.normal_(self.cls_token, std=0.02)

        nn.init.xavier_uniform_(self.fc.weight)
        if self.fc.bias is not None:
            nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        # Reset stored feature before forward
        self._feature = None

        # Run backbone forward; hook will capture feature map
        _ = self.backbone(x)

        feat = self._feature
        if feat is None:
            raise RuntimeError(
                "Feature hook did not capture any output. "
                "Check that the hooked Conv2d is actually used in forward."
            )

        B, C, H, W = feat.shape  # (B, C, H, W)

        # (B, C, H, W) -> (B, H*W, C)
        tokens = feat.flatten(2).transpose(1, 2)

        # Add CLS token at the beginning of the sequence
        cls_tokens = self.cls_token.expand(B, 1, C)      # (B, 1, C)
        tokens = torch.cat([cls_tokens, tokens], dim=1)  # (B, 1 + H*W, C)

        # Transformer expects (seq_len, B, C)
        tokens = tokens.transpose(0, 1)                  # (1 + H*W, B, C)

        # Transformer encoder
        trans_out = self.transformer(tokens)             # (1 + H*W, B, C)

        # Take CLS output
        cls_out = trans_out[0]                           # (B, C)

        # Final classification
        out = self.fc(cls_out)                           # (B, num_classes)
        return out
import torch
import torch.nn as nn

class CBAMResNetWithTransformer(nn.Module):
    """
    Hybrid model:
    - Uses CBAMResNet as CNN backbone
    - Extracts last Conv2D feature map via forward hook
    - Feeds flattened tokens into a TransformerEncoder
    - Uses CLS token for classification
    """
    def __init__(
        self,
        num_classes=4,
        nhead=8,
        num_layers=1,
        dim_feedforward=1024,
        dropout=0.1,
    ):
        super().__init__()

        # 1) Backbone
        self.backbone = CBAMResNet(num_classes=num_classes)

        # Remove original classifier
        if hasattr(self.backbone, "fc"):
            self.backbone.fc = nn.Identity()

        # 2) Find the last conv layer
        last_conv = None
        for m in self.backbone.modules():
            if isinstance(m, nn.Conv2d):
                last_conv = m

        if last_conv is None:
            raise RuntimeError("Could not locate Conv2d layer inside CBAMResNet.")

        # Store intermediate feature output
        self._feature = None

        def hook_fn(module, input, output):
            self._feature = output

        last_conv.register_forward_hook(hook_fn)

        # 3) Transformer embed dimension (C from conv feature)
        d_model = last_conv.out_channels

        # ensure head division
        if d_model % nhead != 0:
            for h in [8,4,2,1]:
                if d_model % h == 0:
                    nhead = h
                    break

        # 4) Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        # CLS token
        self.cls_token = nn.Parameter(torch.zeros(1,1,d_model))

        # Classifier
        self.fc = nn.Linear(d_model, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        self._feature = None

        _ = self.backbone(x)

        feat = self._feature
        if feat is None:
            raise RuntimeError("Hook did not receive feature map.")

        B, C, H, W = feat.shape

        # Flatten to tokens
        tokens = feat.flatten(2).transpose(1,2)  # (B, H*W, C)

        # CLS token
        cls = self.cls_token.expand(B,1,C)
        tokens = torch.cat([cls, tokens], dim=1)

        # Transformer expects (seq_len, batch, embed)
        tokens = tokens.transpose(0,1)

        out = self.transformer(tokens)

        cls_out = out[0]  # (B, C)

        return self.fc(cls_out)
