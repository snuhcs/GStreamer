//
//  RlgrHandler.cpp
//  3d-gaussian-streaming-client
//
//  Created by Kyungjin Lee on 7/29/24.
//

#include "RlgrHandler.h"

uint64_t _s2u(int64_t val)
{
    uint64_t dval;

    if (val < 0)
    {
        dval = -val;
        return (dval << 1) - 1;
    }
    else
    {
        dval = val;
        return (dval << 1);
    }
}

int64_t _u2s(uint64_t val)
{
    int64_t dval = val >> 1;
    if (val & 0x1)
        return -dval - 1;
    else
        return dval;
}

RlgrHandler::RlgrHandler()
{
    this->filesize = 0;
    this->bufferPos = 0;
    this->bits = 0;
    this->data = 0;
    this->buffer = std::vector<uint8_t>(); // Ensure buffer is initialized

}

uint_least8_t RlgrHandler::eof()
{
    this->fill();
    return (this->bufferPos >= this->buffer.size()) &&
           (!(this->bits / LEAST8_BITS)) &&
           (!(this->data & MASK(this->bits)));
}


void RlgrHandler::flush()
{
    uint_least8_t data;
    while (this->bits >= LEAST8_BITS)
    {
        this->bits -= LEAST8_BITS;
        this->filesize += LEAST8_BITS;
        data = ((this->data) >> (this->bits)) & UINT_LEAST8_MAX;
        if (this->bufferPos < this->buffer.size())
        {
            printf("this happening\n");
            this->buffer[this->bufferPos++] = data;
        }
        else
        {
            this->buffer.push_back(data);
            this->bufferPos++;
        }
    }
}


void RlgrHandler::fill()
{
    uint_least8_t data;
    while (this->bits <= (64 - LEAST8_BITS))
    {
        if (this->bufferPos < this->buffer.size())
        {
            data = this->buffer[this->bufferPos++];
            this->data = (this->data << LEAST8_BITS) + data;
            this->bits += LEAST8_BITS;
        }
        else
        {
            return;
        }
    }
}

uint_least8_t RlgrHandler::read()
{
    if (!this->bits)
        this->fill();
    this->bits--;
    return (this->data >> this->bits) & 0x1;
}


uint64_t RlgrHandler::read(uint_least8_t bits)
{
    if (bits > (64 - LEAST8_BITS))
    {
        uint64_t data = this->read(bits - 64 / 2) << (64 / 2);
        return data + this->read(64 / 2);
    }

    this->fill();
    if (this->bits < bits) // Ensure there are enough bits to read
    {
        printf("this->bits: %d curr bits: %d\n", this->bits,bits);
        printf("error\n");// Handle the error, possibly throw an exception
    }
    this->bits -= bits;
    return (this->data >> this->bits) & MASK(bits);
}


void RlgrHandler::read(void *ptr, size_t size, size_t count)
{
    if (size == 8)
    {
        while (count--)
        {
            *((uint64_t *)ptr) = this->read(64);
            ptr = ((uint64_t *)ptr) + 1;
        }
        return;
    }
    if (size == 4)
    {
        while (count--)
        {
            *((uint32_t *)ptr) = this->read(32);
            ptr = ((uint32_t *)ptr) + 1;
        }
        return;
    }
    if (size == 2)
    {
        while (count--)
        {
            *((uint16_t *)ptr) = this->read(16);
            ptr = ((uint16_t *)ptr) + 1;
        }
        return;
    }
    count *= size;
    while (count--)
    {
        *((uint8_t *)ptr) = this->read(8);
        ptr = ((uint8_t *)ptr) + 1;
    }
}

void RlgrHandler::write(uint_least8_t data)
{
    this->data <<= 1;
    if (data)
        this->data++;
    this->bits++;

    if (this->bits >= LEAST8_BITS)
        this->flush();
}

void RlgrHandler::write(uint64_t data, uint_least8_t bits)
{
    if (bits > (64 - LEAST8_BITS))
    {
        this->write(data >> (64 / 2), bits - 64 / 2);
        this->write(data & MASK(64 / 2), 64 / 2);
        return;
    }

    this->data = (this->data << bits) | (data & MASK(bits));
    this->bits += bits;
    this->flush();
}


void RlgrHandler::write(void *ptr, size_t size, size_t count)
{
    if (size == 8)
    {
        while (count--)
        {
            this->write(*((uint64_t *)ptr), 64);
            ptr = ((uint64_t *)ptr) + 1;
        }
        return;
    }
    if (size == 4)
    {
        while (count--)
        {
            this->write(*((uint32_t *)ptr), 32);
            ptr = ((uint32_t *)ptr) + 1;
        }
        return;
    }
    if (size == 2)
    {
        while (count--)
        {
            this->write(*((uint16_t *)ptr), 16);
            ptr = ((uint16_t *)ptr) + 1;
        }
        return;
    }
    count *= size;
    while (count--)
    {
        this->write(*((uint8_t *)ptr), 8);
        ptr = ((uint8_t *)ptr) + 1;
    }
}

uint64_t RlgrHandler::grRead(uint_least8_t bits)
{
    uint64_t p = 0;

    while (this->read())
    {
        p++;
        if (p >= 32)
            return this->read(32);
    }

    return (p << bits) + this->read(bits);
}

void RlgrHandler::grWrite(uint64_t data, uint_least8_t bits)
{
    uint64_t p = data >> bits;

    if (p < 32)
    {
        this->write(MASK(p + 1) - 1, p + 1);
        this->write(data & MASK(bits), bits);
    }
    else
    {
        this->write(MASK(32), 32);
        this->write(data, 32);
    }
}

void RlgrHandler::rlgrRead(int64_t *seq, size_t N, uint_least8_t flagSigned)
{
    uint64_t u;

    uint64_t k_P = 0;
    uint64_t k_RP = 2 * L;
    uint64_t m = 0;

    uint64_t k;
    uint64_t k_R;
    uint64_t p;

    size_t n = 0;
    while (n < N)
    {
        k = k_P / L;
        k_R = k_RP / L;

        if (k)
        {
            // "Run" mode
            m = 0;
            while (this->read())
            {
                m += 0x1 << k;

                // Adapt k_P
                k_P += U1;
                k = k_P / L;
            }
            m += this->read(k);
            while (m--)
                seq[n++] = 0;
            if (n >= N)
                break;
            u = this->grRead(k_R);
            seq[n++] = flagSigned ? _u2s(u + 1) : u + 1;

            // Adapt k_RP
            p = u >> k_R;
            if (p)
            {
                k_RP += p - 1;
                if (k_RP > 32 * L)
                    k_RP = 32 * L;
            }
            else
            {
                if (k_RP < 2)
                    k_RP = 0;
                else
                    k_RP -= 2;
            }

            // Adapt k_P
            if (k_P < D1)
                k_P = 0;
            else
                k_P -= D1;
        }
        else
        {
            // "No run" mode
            u = this->grRead(k_R);
            seq[n++] = flagSigned ? _u2s(u) : u;

            // Adapt k_RP
            p = u >> k_R;
            if (p)
            {
                k_RP = k_RP + p - 1;
                if (k_RP > 32 * L)
                    k_RP = 32 * L;
            }
            else
            {
                if (k_RP < 2)
                    k_RP = 0;
                else
                    k_RP -= 2;
            }

            // Adapt k_P
            if (u)
            {
                if (k_P < D0)
                    k_P = 0;
                else
                    k_P -= D0;
            }
            else
                k_P += U0;
        }
    }
}

void RlgrHandler::rlgrWrite(int64_t *seq, size_t N, uint_least8_t flagSigned)
{
    uint64_t u;

    uint64_t k_P = 0;
    uint64_t k_RP = 2 * L;
    uint64_t m = 0;

    uint64_t k;
    uint64_t k_R;
    uint64_t p;

    for (size_t n = 0; n < N; n++)
    {
        u = flagSigned ? _s2u(seq[n]) : seq[n];

        k = k_P / L;
        k_R = k_RP / L;

        if (k)
        {
            // "Run" mode

            if (u)
            {
                u--;

                // End run of 0s
                this->write(0);
                this->write(m, k);
                this->grWrite(u, k_R);

                // Adapt k_RP
                p = u >> k_R;
                if (p)
                {
                    k_RP += p - 1;
                    if (k_RP > (32 * L))
                        k_RP = 32 * L;
                }
                else
                {
                    if (k_RP < 2)
                        k_RP = 0;
                    else
                        k_RP -= 2;
                }

                // Adapt k_P
                if (k_P < D1)
                    k_P = 0;
                else
                    k_P -= D1;

                m = 0;
            }
            else
            {
                // Continue run of 0s
                m++;
                if (m == (0x1 << k))
                {
                    this->write(1);

                    // Adapt k_P
                    k_P += U1;

                    m = 0;
                }
            }
        }
        else
        {
            // "No run" mode
            this->grWrite(u, k_R);

            // Adapt k_RP
            p = u >> k_R;
            if (p)
            {
                k_RP = k_RP + p - 1;
                if (k_RP > 32 * L)
                    k_RP = 32 * L;
            }
            else
            {
                if (k_RP < 2)
                    k_RP = 0;
                else
                    k_RP -= 2;
            }

            // Adapt k_P
            if (u)
            {
                if (k_P < D0)
                    k_P = 0;
                else
                    k_P -= D0;
            }
            else
                k_P += U0;

            m = 0;
        }
    }

    if (k && !u)
    {
        this->write(0);
        this->write(m, k_P / L);
    }
}
